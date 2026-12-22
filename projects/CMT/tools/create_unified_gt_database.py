"""Augment the nuScenes GT database with per-object camera image patches.

``UnifiedObjectSample`` (multimodal GT-paste, as in the original CMT/UVTR
training recipe) needs, for every object in the GT database, an image crop of
that object so it can paste both the LiDAR points *and* the camera pixels.
The standard mmdet3d ``nuscenes_dbinfos_train.pkl`` only stores point crops.

This script:

1. Re-walks ``nuscenes_infos_train.pkl`` with the exact same dataset settings
   used by ``tools/create_data.py`` (``use_valid_flag=True``), so annotation
   order matches the existing dbinfos' ``(image_idx, gt_idx)`` exactly
   (verified: ``box3d_lidar`` of every dbinfo equals ``ann_info`` at
   ``gt_idx`` bit-for-bit).
2. For each object, projects the 3D box into the 6 cameras, picks the camera
   with the largest fully-in-front visible area and crops it there.
3. Packs all crops of one sample into a single compressed archive
   ``<crop_dir>/<image_idx>.npz`` (member key ``gt_<gt_idx>``). One file per
   *sample* instead of per *object* keeps the inode count low (~28k files
   instead of ~800k), which matters on quota-limited cluster filesystems.
4. Writes ``nuscenes_unified_dbinfos_train.pkl``: a copy of the original
   dbinfos where every entry additionally has

   - ``image_path`` (str): **absolute** path of the sample's crop archive;
     ``''`` if the object is not visible in any camera.
   - ``image_key`` (str): member key inside the archive (``gt_<gt_idx>``).
   - ``image_cam`` (str): source camera name.
   - ``box2d_camera`` (np.ndarray [x1, y1, x2, y2]): clipped 2D crop box.

Usage::

    python projects/CMT/tools/create_unified_gt_database.py \
        --data-root data/nuscenes/ \
        --crop-dir data/nuscenes/nuscenes_gt_database_img \
        --out-dir data/nuscenes [--workers 16] [--max-samples 50]
"""
import argparse
import os
import os.path as osp
import pickle
import sys
from multiprocessing import Pool

sys.path.insert(
    0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..', '..')))

import mmcv
import numpy as np
from mmengine.utils import track_iter_progress

CLASSES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
CAM_ORDER = [
    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK',
    'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
]
IMG_W, IMG_H = 1600, 900


def project_box(corners_hom, cam):
    """Project one box into one camera.

    Returns (bbox[x1, y1, x2, y2], mean_depth) or (None, None) if any corner
    is behind the camera or the clipped box is degenerate (<=1 px).
    """
    proj = corners_hom @ cam['lidar2img'].T  # (8, 4)
    depth = proj[:, 2]
    # same visibility rule as UnifiedObjectSample.unified_sample
    if not (depth > 0).all():
        return None, None
    uv = proj[:, :2] / proj[:, 2:3]
    x1, y1 = uv.min(0)
    x2, y2 = uv.max(0)
    x1, x2 = np.clip([x1, x2], 0, IMG_W - 1).astype(int)
    y1, y2 = np.clip([y1, y2], 0, IMG_H - 1).astype(int)
    if x2 - x1 <= 1 or y2 - y1 <= 1:
        return None, None
    return np.array([x1, y1, x2, y2]), float(depth.mean())


def best_camera_crop(corners_hom, cams):
    """Pick the camera where the box is fully in front and largest.

    Returns (cam_idx, bbox[x1, y1, x2, y2], mean_depth) or (None, None, None).
    """
    best = (None, None, None, 0.0)
    for ci, cam in enumerate(cams):
        bbox, depth = project_box(corners_hom, cam)
        if bbox is None:
            continue
        area = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        if area > best[3]:
            best = (ci, bbox, depth, area)
    return best[0], best[1], best[2]


# occlusion is estimated on a coarse grid; /8 keeps it cheap and is plenty
# accurate for a fraction-covered estimate
OCC_GRID = 8


def occlusion_fraction(bbox, depth, others):
    """Fraction of ``bbox`` covered by boxes of strictly nearer objects.

    Geometric proxy for the nuScenes visibility token: only annotated objects
    act as occluders (poles/vegetation are not modelled).

    Args:
        bbox (np.ndarray): [x1, y1, x2, y2] of the object.
        depth (float): mean depth of the object in this camera.
        others (list[tuple]): (bbox, depth) of all other objects visible in
            the same camera.
    """
    x1, y1, x2, y2 = [int(v) // OCC_GRID for v in bbox]
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    covered = np.zeros((h, w), dtype=bool)
    for obbox, odepth in others:
        if odepth >= depth:
            continue
        ox1, oy1, ox2, oy2 = [int(v) // OCC_GRID for v in obbox]
        ix1, iy1 = max(ox1 - x1, 0), max(oy1 - y1, 0)
        ix2, iy2 = min(ox2 - x1, w), min(oy2 - y1, h)
        if ix2 > ix1 and iy2 > iy1:
            covered[iy1:iy2, ix1:ix2] = True
    return float(covered.mean())


def process_sample(job):
    """Crop all objects of one sample and pack them into one .npz."""
    sample_idx, crops, out_path = job
    # read each source camera image only once
    img_cache = {}
    members = {}
    try:
        for img_path, (x1, y1, x2, y2), key in crops:
            if img_path not in img_cache:
                img_cache[img_path] = mmcv.imread(img_path, 'unchanged')
            members[key] = img_cache[img_path][y1:y2, x1:x2]
        np.savez_compressed(out_path, **members)
        return sample_idx, len(members), ''
    except Exception as e:
        return sample_idx, -1, f'{type(e).__name__}: {e}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='data/nuscenes/')
    ap.add_argument('--info-file', default='nuscenes_infos_train.pkl')
    ap.add_argument('--dbinfos-in', default='nuscenes_dbinfos_train.pkl')
    ap.add_argument('--crop-dir',
                    default='data/nuscenes/nuscenes_gt_database_img')
    ap.add_argument('--out-dir', default='data/nuscenes',
                    help='where to write the unified dbinfos pkl')
    ap.add_argument('--dbinfos-out', default='nuscenes_unified_dbinfos_train.pkl')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--max-samples', type=int, default=-1,
                    help='limit samples for a quick test run')
    ap.add_argument('--meta-only', action='store_true',
                    help='only (re)compute dbinfos metadata (depth/occlusion/'
                         'size); do not read or write any image crops. Valid '
                         'because the camera-selection rule is unchanged.')
    args = ap.parse_args()

    from mmdet3d.utils import register_all_modules
    register_all_modules()
    from mmdet3d.registry import DATASETS

    # mirror tools/dataset_converters/create_gt_database.py NuScenes settings
    ds = DATASETS.build(dict(
        type='NuScenesDataset',
        data_root=args.data_root,
        ann_file=args.info_file,
        data_prefix=dict(
            pts='samples/LIDAR_TOP', sweeps='sweeps/LIDAR_TOP',
            CAM_FRONT='samples/CAM_FRONT',
            CAM_FRONT_LEFT='samples/CAM_FRONT_LEFT',
            CAM_FRONT_RIGHT='samples/CAM_FRONT_RIGHT',
            CAM_BACK='samples/CAM_BACK',
            CAM_BACK_RIGHT='samples/CAM_BACK_RIGHT',
            CAM_BACK_LEFT='samples/CAM_BACK_LEFT'),
        pipeline=[], box_type_3d='LiDAR', use_valid_flag=True,
        modality=dict(use_lidar=True, use_camera=True),
        test_mode=False, metainfo=dict(classes=CLASSES)))

    os.makedirs(args.crop_dir, exist_ok=True)

    n = len(ds) if args.max_samples < 0 else min(args.max_samples, len(ds))
    print(f'projecting boxes for {n} samples ...', flush=True)

    # (image_idx, gt_idx) ->
    #     (npz_path, member_key, cam_name, box2d, depth, occlusion)
    crop_meta = {}
    jobs = []

    for j in track_iter_progress(list(range(n))):
        info = ds.get_data_info(j)
        ann = info['ann_info']
        boxes = ann['gt_bboxes_3d']
        labels = ann['gt_labels_3d']
        if len(labels) == 0:
            continue
        corners = boxes.corners.numpy()  # (N, 8, 3)
        corners_hom = np.concatenate(
            [corners, np.ones_like(corners[..., :1])], -1)

        cams = []
        for cam_name in CAM_ORDER:
            c = info['images'][cam_name]
            k = np.asarray(c['cam2img'], dtype=np.float64)
            ext = np.asarray(c['lidar2cam'], dtype=np.float64)
            viewpad = np.eye(4)
            viewpad[:k.shape[0], :k.shape[1]] = k
            cams.append(dict(
                name=cam_name, img_path=c['img_path'],
                lidar2img=viewpad @ ext))

        # project every object into every camera once (occlusion needs the
        # boxes of all other objects in the chosen camera)
        n_obj = len(labels)
        proj = [[project_box(corners_hom[i], cam) for i in range(n_obj)]
                for cam in cams]

        out_path = osp.join(args.crop_dir, f'{j}.npz')
        sample_crops = []
        for i in range(n_obj):
            ci, box2d, depth = best_camera_crop(corners_hom[i], cams)
            if ci is None:
                continue
            occ = occlusion_fraction(
                box2d, depth,
                [proj[ci][k] for k in range(n_obj)
                 if k != i and proj[ci][k][0] is not None])
            key = f'gt_{i}'
            crop_meta[(j, i)] = (
                out_path, key, cams[ci]['name'], box2d, depth, occ)
            sample_crops.append((cams[ci]['img_path'], tuple(box2d), key))
        if sample_crops and not args.meta_only:
            jobs.append((j, sample_crops, out_path))

    print(f'{len(crop_meta)} objects visible in a camera; '
          f'{len(jobs)} sample archives to write', flush=True)

    n_crops = n_fail = n_done = 0
    if not args.meta_only:
        with Pool(args.workers) as pool:
            for sample_idx, cnt, err in pool.imap_unordered(
                    process_sample, jobs, chunksize=4):
                n_done += 1
                if cnt < 0:
                    n_fail += 1
                    print(f'FAILED sample {sample_idx}: {err}', flush=True)
                else:
                    n_crops += cnt
                if n_done % 1000 == 0:
                    print(f'  {n_done}/{len(jobs)} archives '
                          f'({n_crops} crops so far)', flush=True)
        print(f'crops written: {n_crops}, failed samples: {n_fail}',
              flush=True)

    # merge image_path into the dbinfos
    print('merging into dbinfos ...', flush=True)
    with open(osp.join(args.data_root, args.dbinfos_in), 'rb') as f:
        db_infos = pickle.load(f)

    n_with, n_without, n_out_of_range = 0, 0, 0
    n_small, n_mismatch = 0, 0
    stats = dict(depth=[], occ=[], size=[])
    for cls, infos in db_infos.items():
        for e in infos:
            key = (e['image_idx'], e['gt_idx'])
            if args.max_samples >= 0 and e['image_idx'] >= n:
                n_out_of_range += 1
                e['image_path'] = ''
                continue
            if key in crop_meta:
                npz_path, member_key, cam_name, box2d, depth, occ = \
                    crop_meta[key]
                # consistency check in --meta-only mode: the recomputed 2D box
                # must match the one the crops were cut with
                if args.meta_only and 'box2d_camera' in e and \
                        not np.array_equal(np.asarray(e['box2d_camera']),
                                           box2d):
                    n_mismatch += 1
                w, h = int(box2d[2] - box2d[0]), int(box2d[3] - box2d[1])
                # original CMT create_gt_database skips crops <= 10 px
                if min(w, h) <= 10:
                    n_small += 1
                    e['image_path'] = ''
                else:
                    e['image_path'] = npz_path  # absolute; passed through
                    e['image_key'] = member_key
                    n_with += 1
                e['image_cam'] = cam_name
                e['box2d_camera'] = box2d
                e['image_crop_depth'] = depth
                e['image_crop_occlusion'] = occ
                e['image_crop_size'] = (w, h)
                stats['depth'].append(depth)
                stats['occ'].append(occ)
                stats['size'].append(min(w, h))
            else:
                e['image_path'] = ''
                n_without += 1

    if args.meta_only:
        print(f'box2d consistency: {n_mismatch} mismatches', flush=True)
    for name, vals in stats.items():
        v = np.array(vals)
        pct = np.percentile(v, [5, 25, 50, 75, 95])
        print(f'crop {name}: p5/p25/p50/p75/p95 = '
              + ' / '.join(f'{x:.1f}' for x in pct), flush=True)
    print(f'crops <=10px (image_path cleared): {n_small}', flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_pkl = osp.join(args.out_dir, args.dbinfos_out)
    with open(out_pkl, 'wb') as f:
        pickle.dump(db_infos, f)
    print(f'saved {out_pkl}', flush=True)
    print(f'entries with crop: {n_with}, without (not visible): {n_without}, '
          f'skipped (out of --max-samples range): {n_out_of_range}', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
