"""Visual + functional check of UnifiedObjectSample (multimodal GT-paste).

Loads a real nuScenes sample, applies ``UnifiedObjectSample`` with the
unified GT database (points + image crops), and renders:

  * BEV before/after (pasted boxes highlighted),
  * two camera views after pasting, with the projected 2D boxes of the
    pasted objects drawn on top — the pasted pixels must sit inside them.

Usage::

    python projects/CMT/tests/vis_unified_sample.py \
        [--dbinfos data/nuscenes/nuscenes_unified_dbinfos_train.pkl] \
        [--index 3] [--out projects/CMT/tests/vis_output]
"""
import argparse
import copy
import os
import os.path as osp
import sys

sys.path.insert(
    0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np

from mmengine.config import Config
from mmdet3d.utils import register_all_modules
from mmdet3d.registry import DATASETS, TRANSFORMS

register_all_modules()
import projects.CMT.cmt  # noqa: F401

CLASSES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]


def build_loaded_sample(cfg, index):
    ds_cfg = cfg.train_dataloader.dataset.copy()
    ds_cfg['pipeline'] = []
    ds = DATASETS.build(ds_cfg)
    info = ds.get_data_info(index)
    loaders = [
        dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5,
             use_dim=[0, 1, 2, 3, 4]),
        dict(type='LoadPointsFromMultiSweeps', sweeps_num=10,
             use_dim=[0, 1, 2, 3, 4]),
        dict(type='LoadMultiViewImageFromFiles'),
        dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    ]
    d = info
    for t in loaders:
        d = TRANSFORMS.build(t)(d)
    return d


def lidar2img_list(cam2img, lidar2cam):
    out = []
    for k, ext in zip(cam2img, lidar2cam):
        k = np.asarray(k, dtype=np.float64)
        ext = np.asarray(ext, dtype=np.float64)
        vp = np.eye(4)
        vp[:k.shape[0], :k.shape[1]] = k
        out.append(vp @ ext)
    return out


def draw_bev(ax, points, boxes, n_orig, title):
    xy = points.tensor[:, :2].numpy()
    ax.scatter(xy[:, 0], xy[:, 1], s=0.2, c='0.6', linewidths=0)
    corners = boxes.corners.numpy()
    for bi, c in enumerate(corners):
        color = 'tab:blue' if bi < n_orig else 'red'
        # bottom face: mmdet3d corners 0-3 lie on the x0 face (vertical), so
        # [0,1,2,3] degenerates to a line in BEV. [0,3,7,4] are the z0 corners.
        ax.add_patch(Polygon(c[[0, 3, 7, 4], :2], closed=True, fill=False,
                             edgecolor=color, lw=1.3))
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.set_xlim(-55, 55)
    ax.set_ylim(-55, 55)


def draw_cam(ax, img, boxes, n_orig, l2i, title):
    ax.imshow(np.clip(np.asarray(img), 0, 255).astype(np.uint8)[..., ::-1])
    H, W = img.shape[:2]
    corners = boxes.corners.numpy()
    n = corners.shape[0]
    homo = np.concatenate(
        [corners.reshape(-1, 3), np.ones((n * 8, 1))], axis=1)
    proj = (homo @ np.asarray(l2i).T).reshape(n, 8, 4)
    for bi, box in enumerate(proj):
        if (box[:, 2] <= 0).any():
            continue
        uv = box[:, :2] / box[:, 2:3]
        x1, y1 = uv.min(0)
        x2, y2 = uv.max(0)
        if x2 < 0 or x1 > W or y2 < 0 or y1 > H:
            continue
        color = 'lime' if bi < n_orig else 'red'
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor=color, lw=1.4))
    ax.set_title(title)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',
                    default='projects/CMT/configs/'
                            'cmt_fusion_voxel0075_vov_1600x640_cbgs.py')
    ap.add_argument('--dbinfos',
                    default='data/nuscenes/nuscenes_unified_dbinfos_train.pkl')
    ap.add_argument('--index', type=int, default=3)
    ap.add_argument('--cams', type=int, nargs=2, default=[0, 3],
                    help='two camera indices to display')
    ap.add_argument('--out', default='projects/CMT/tests/vis_output')
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)

    cfg = Config.fromfile(args.config)
    data_root = cfg.train_dataloader.dataset.data_root

    sampler_cfg = dict(
        type='UnifiedDataBaseSampler',
        data_root=data_root,
        info_path=args.dbinfos,
        # keep in sync with the train config
        img_crop_filter=dict(min_size=20, max_depth=55, max_occlusion=0.8),
        rate=1.0,
        prepare=dict(
            filter_by_difficulty=[-1],
            filter_by_min_points=dict(
                car=5, truck=5, bus=5, trailer=5, construction_vehicle=5,
                traffic_cone=5, barrier=5, motorcycle=5, bicycle=5,
                pedestrian=5)),
        classes=CLASSES,
        sample_groups=dict(
            car=2, truck=3, construction_vehicle=7, bus=4, trailer=6,
            barrier=2, motorcycle=6, bicycle=6, pedestrian=2, traffic_cone=2),
        points_loader=dict(
            type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5,
            use_dim=[0, 1, 2, 3, 4]))

    t = TRANSFORMS.build(dict(
        type='UnifiedObjectSample', sample_2d=True, mixup_rate=0.5,
        db_sampler=sampler_cfg))

    d = build_loaded_sample(cfg, args.index)
    before = dict(
        points=copy.deepcopy(d['points']),
        gt_bboxes_3d=copy.deepcopy(d['gt_bboxes_3d']),
        img=[im.copy() for im in d['img']])
    n_orig = len(d['gt_labels_3d'])

    out = t(d)
    n_total = len(out['gt_labels_3d'])
    print(f'objects: {n_orig} original -> {n_total} after paste '
          f'({n_total - n_orig} sampled)', flush=True)
    assert n_total > n_orig, 'sampler pasted nothing — check the database'

    l2i = lidar2img_list(out['cam2img'], out['lidar2cam'])
    c0, c1 = args.cams
    fig, axes = plt.subplots(2, 2, figsize=(20, 13))
    draw_bev(axes[0, 0], before['points'], before['gt_bboxes_3d'], n_orig,
             f'BEV — original ({n_orig} boxes)')
    draw_bev(axes[0, 1], out['points'], out['gt_bboxes_3d'], n_orig,
             f'BEV — after UnifiedObjectSample (+{n_total - n_orig} pasted, red)')
    draw_cam(axes[1, 0], out['img'][c0], out['gt_bboxes_3d'], n_orig, l2i[c0],
             f'cam{c0} after paste — red = pasted objects (mixup 0.5)')
    draw_cam(axes[1, 1], out['img'][c1], out['gt_bboxes_3d'], n_orig, l2i[c1],
             f'cam{c1} after paste — red = pasted objects (mixup 0.5)')
    fig.suptitle('UnifiedObjectSample: multimodal GT-paste (points + image crops)',
                 fontsize=14)
    fig.tight_layout()
    out_path = osp.join(args.out, f'unified_sample_{args.index}.png')
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    print('saved', out_path, flush=True)


if __name__ == '__main__':
    main()
