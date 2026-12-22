"""Visualize the CMT LiDAR-camera 3D augmentations on a real nuScenes sample.

For a fusion detector the images are *not* transformed by a 3D-scene
augmentation; instead the camera extrinsics (``lidar2cam``) are updated so the
projection stays consistent. This script demonstrates that visually:

  * BEV panel: point cloud + 3D boxes, before vs. after augmentation.
  * Camera panels: the 3D boxes projected onto the (unchanged) camera image,
    once with the original calibration and once with the augmented boxes +
    augmented calibration. Both overlays should hug the same real objects.

Usage::

    python projects/CMT/tests/vis_augs.py \
        --config projects/CMT/configs/cmt_fusion_voxel0075_vov_1600x640_cbgs.py \
        --index 3 --out projects/CMT/tests/vis_output
"""
import argparse
import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from mmengine.config import Config
from mmdet3d.utils import register_all_modules
from mmdet3d.registry import DATASETS, TRANSFORMS

register_all_modules()
import projects.CMT.cmt  # noqa: F401


# 12 edges of a box given its 8 corners (mmdet3d corner order)
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]


def build_loaded_sample(cfg, index):
    """Return the input dict after loading transforms only (no ObjectSample/aug)."""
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


def draw_bev(ax, points, boxes, title, color):
    xy = points.tensor[:, :2].numpy()
    ax.scatter(xy[:, 0], xy[:, 1], s=0.2, c='0.6', linewidths=0)
    corners = boxes.corners.numpy()  # (N,8,3)
    for c in corners:
        # bottom face: mmdet3d corners 0-3 lie on the x0 face (vertical), so
        # [0,1,2,3] degenerates to a line in BEV. [0,3,7,4] are the z0 corners.
        bev = c[[0, 3, 7, 4], :2]
        ax.add_patch(Polygon(bev, closed=True, fill=False, edgecolor=color, lw=1.2))
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')


def draw_projected_boxes(ax, img, boxes, l2i, title, color):
    ax.imshow(np.asarray(img).astype(np.uint8)[..., ::-1])  # BGR->RGB
    H, W = img.shape[:2]
    corners = boxes.corners.numpy()  # (N,8,3)
    n = corners.shape[0]
    homo = np.concatenate([corners.reshape(-1, 3),
                           np.ones((n * 8, 1))], axis=1)
    proj = (homo @ np.asarray(l2i).T).reshape(n, 8, 4)
    for box in proj:
        if (box[:, 2] <= 0.1).any():  # skip boxes partly behind the camera
            continue
        uv = box[:, :2] / box[:, 2:3]
        if (uv[:, 0].max() < 0 or uv[:, 0].min() > W or
                uv[:, 1].max() < 0 or uv[:, 1].min() > H):
            continue
        for a, b in BOX_EDGES:
            ax.plot([uv[a, 0], uv[b, 0]], [uv[a, 1], uv[b, 1]],
                    c=color, lw=1.0)
    ax.set_title(title)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',
                    default='projects/CMT/configs/'
                            'cmt_fusion_voxel0075_vov_1600x640_cbgs.py')
    ap.add_argument('--index', type=int, default=3)
    ap.add_argument('--out', default='projects/CMT/tests/vis_output')
    ap.add_argument('--cam', type=int, default=0,
                    help='camera index for the projection panels')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)

    cfg = Config.fromfile(args.config)
    base = build_loaded_sample(cfg, args.index)

    import copy
    orig = copy.deepcopy(base)

    # apply the two 3D augmentations
    rot = TRANSFORMS.build(dict(
        type='GlobalRotScaleTransAll',
        rot_range=[-0.3925 * 2, 0.3925 * 2],
        scale_ratio_range=[0.9, 1.1],
        translation_std=[0.5, 0.5, 0.5]))
    flip = TRANSFORMS.build(dict(
        type='CustomRandomFlip3D', sync_2d=False,
        flip_ratio_bev_horizontal=0.5, flip_ratio_bev_vertical=0.5))
    aug = flip(rot(copy.deepcopy(base)))

    ci = args.cam
    l2i_orig = lidar2img_list(orig['cam2img'], orig['lidar2cam'])[ci]
    l2i_aug = lidar2img_list(aug['cam2img'], aug['lidar2cam'])[ci]
    img = orig['img'][ci]  # image is identical before/after the 3D aug

    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    draw_bev(axes[0, 0], orig['points'], orig['gt_bboxes_3d'],
             'BEV — original', 'tab:blue')
    draw_bev(axes[0, 1], aug['points'], aug['gt_bboxes_3d'],
             'BEV — after GlobalRotScaleTransAll + CustomRandomFlip3D',
             'tab:red')
    draw_projected_boxes(
        axes[1, 0], img, orig['gt_bboxes_3d'], l2i_orig,
        f'cam{ci}: original boxes + original calib', 'lime')
    draw_projected_boxes(
        axes[1, 1], img, aug['gt_bboxes_3d'], l2i_aug,
        f'cam{ci}: augmented boxes + augmented calib '
        '(should still hug the same objects)', 'red')
    fig.suptitle(
        'CMT 3D augmentation: images are unchanged; extrinsics compensate so '
        'projections stay aligned', fontsize=14)
    fig.tight_layout()
    out_path = os.path.join(args.out, f'aug_sample{args.index}_cam{ci}.png')
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    print('saved', out_path)


if __name__ == '__main__':
    main()
