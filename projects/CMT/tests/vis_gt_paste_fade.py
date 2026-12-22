"""Render one PNG per training epoch to verify the 15e+5e GT-paste fade.

Builds the REAL training dataset from a config (including the ``CBGSDataset``
wrapper), then walks the requested epochs in order, firing
``GTPasteFadeHook.before_train_epoch`` exactly as the runner would. For each
epoch it draws ONE figure containing

  * the BEV point cloud with the 3D boxes, and
  * two camera views with the same boxes projected onto them,

so early epochs (GT-paste ON) can be compared against late epochs
(GT-paste faded) side by side across files.

Why this exists: ``mmdet.PipelineSwitchHook`` silently does nothing under
``CBGSDataset`` (see ``cmt/hooks.py``), so the fade is worth checking by eye.

The script still doubles as a regression test: it exits non-zero unless
``UnifiedObjectSample`` actually leaves the pipeline at ``switch_epoch`` and
the box count drops.

Usage::

    python projects/CMT/tests/vis_gt_paste_fade.py \
        --config projects/CMT/configs/cmt_fusion_voxel0100_r50_800x320_cbgs.py \
        --index 3 --epochs 0 5 10 15 19 --out projects/CMT/tests/vis_output

Use a fusion config for camera panels; the lidar-only config has no images
and renders BEV alone. Building CBGSDataset indexes the whole train split, so
start-up takes a few minutes (``--no-cbgs`` bypasses the wrapper, but then
the wrapper-unwrapping -- the actual bug -- is NOT exercised).
"""
import argparse
import logging
import os
import os.path as osp
import sys

sys.path.insert(
    0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import torch

from mmengine.config import Config
from mmdet3d.utils import register_all_modules
from mmdet3d.registry import DATASETS, HOOKS

register_all_modules()
import projects.CMT.cmt  # noqa: F401

# BEV footprint = the BOTTOM face. mmdet3d corner order puts corners 0-3 on
# the x0 face (a *vertical* plane), so [0,1,2,3] collapses to a line in BEV.
BOTTOM_FACE = [0, 3, 7, 4]
# 12 edges of a box given its 8 corners (mmdet3d corner order)
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]


def pipeline_names(dataset):
    return [type(t).__name__ for t in dataset.pipeline.transforms]


def innermost(dataset):
    while hasattr(dataset, 'dataset'):
        dataset = dataset.dataset
    return dataset


def lidar2img_list(cam2img, lidar2cam):
    """Compose lidar->image from the (augmentation-updated) calibration."""
    out = []
    for k, ext in zip(cam2img, lidar2cam):
        k = np.asarray(k, dtype=np.float64)
        ext = np.asarray(ext, dtype=np.float64)
        vp = np.eye(4)
        vp[:k.shape[0], :k.shape[1]] = k
        out.append(vp @ ext)
    return out


def get_sample(dataset, index, seed):
    """Fetch one sample with a fixed seed so epochs stay comparable."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = dataset[index]
    pts = data['inputs']['points'].numpy()
    boxes = data['data_samples'].gt_instances_3d.bboxes_3d
    meta = data['data_samples'].metainfo

    imgs = data['inputs'].get('img', None)
    if imgs is not None:
        if isinstance(imgs, torch.Tensor):          # (N, C, H, W)
            imgs = [im.permute(1, 2, 0).numpy() for im in imgs]
        else:
            imgs = [np.asarray(im) for im in imgs]
    l2i = None
    if imgs is not None and 'cam2img' in meta and 'lidar2cam' in meta:
        l2i = lidar2img_list(meta['cam2img'], meta['lidar2cam'])
    return pts, boxes, imgs, l2i


def draw_bev(ax, pts, boxes, color):
    ax.scatter(pts[:, 0], pts[:, 1], s=0.15, c='0.65', linewidths=0)
    for c in boxes.corners.numpy():
        ax.add_patch(Polygon(c[BOTTOM_FACE, :2], closed=True, fill=False,
                             edgecolor=color, lw=1.3))
    ax.set_title(f'BEV — {len(boxes)} boxes, {len(pts)} points', fontsize=11)
    ax.set_aspect('equal')
    ax.set_xlim(-55, 55)
    ax.set_ylim(-55, 55)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')


def draw_cam(ax, img, boxes, l2i, title, color):
    img = np.clip(np.asarray(img), 0, 255).astype(np.uint8)[..., ::-1]  # BGR->RGB
    ax.imshow(img)
    H, W = img.shape[:2]
    corners = boxes.corners.numpy()
    n = corners.shape[0]
    if n:
        homo = np.concatenate(
            [corners.reshape(-1, 3), np.ones((n * 8, 1))], axis=1)
        proj = (homo @ np.asarray(l2i).T).reshape(n, 8, 4)
        drawn = 0
        for box in proj:
            if (box[:, 2] <= 0.1).any():      # partly behind the camera
                continue
            uv = box[:, :2] / box[:, 2:3]
            if (uv[:, 0].max() < 0 or uv[:, 0].min() > W or
                    uv[:, 1].max() < 0 or uv[:, 1].min() > H):
                continue
            for a, b in BOX_EDGES:
                ax.plot([uv[a, 0], uv[b, 0]], [uv[a, 1], uv[b, 1]],
                        c=color, lw=1.0)
            drawn += 1
        title = f'{title} — {drawn} boxes visible'
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')


class _StubRunner:
    """Minimal stand-in for the mmengine Runner, as the hook sees it."""

    def __init__(self, dataset, epoch):
        self.epoch = epoch
        self.logger = logging.getLogger('vis_gt_paste_fade')
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            self.logger.addHandler(logging.StreamHandler())

        class _Loader:
            persistent_workers = False

        self.train_dataloader = _Loader()
        self.train_dataloader.dataset = dataset


def render_epoch(epoch, paste_on, pts, boxes, imgs, l2i, cams, cfg_name,
                 out_dir, index):
    color = 'tab:red' if paste_on else 'tab:blue'
    state = 'GT-paste ON' if paste_on else 'GT-paste FADED (dropped)'

    have_cams = imgs is not None and l2i is not None
    if have_cams:
        fig = plt.figure(figsize=(19, 8.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.45])
        ax_bev = fig.add_subplot(gs[:, 0])
        axes_cam = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    else:
        fig, ax_bev = plt.subplots(figsize=(9, 9))
        axes_cam = []

    draw_bev(ax_bev, pts, boxes, color)
    for ax, ci in zip(axes_cam, cams):
        if ci < len(imgs):
            draw_cam(ax, imgs[ci], boxes, l2i[ci], f'camera {ci}', color)

    fig.suptitle(
        f'epoch {epoch:02d} — {state}   |   {len(boxes)} boxes, '
        f'{len(pts)} points   |   {cfg_name} sample {index}',
        fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = osp.join(out_dir, f'fade_{cfg_name}_idx{index}_epoch{epoch:02d}.png')
    fig.savefig(path, dpi=105, bbox_inches='tight')
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',
                    default='projects/CMT/configs/'
                            'cmt_fusion_voxel0100_r50_800x320_cbgs.py')
    ap.add_argument('--index', type=int, default=3)
    ap.add_argument('--epochs', type=int, nargs='+',
                    default=[0, 5, 10, 15, 19],
                    help='epochs to render, ascending')
    ap.add_argument('--cams', type=int, nargs=2, default=[0, 3],
                    help='two camera indices to display')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='projects/CMT/tests/vis_output')
    ap.add_argument('--no-cbgs', action='store_true',
                    help='bypass the CBGS wrapper (does NOT test the fix)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    epochs = sorted(args.epochs)

    cfg = Config.fromfile(args.config)
    cfg_name = osp.splitext(osp.basename(args.config))[0]
    fade_cfgs = [h for h in cfg.get('custom_hooks', [])
                 if 'Fade' in h['type'] or 'PipelineSwitch' in h['type']]
    if not fade_cfgs:
        raise SystemExit(
            f'{osp.basename(args.config)} has no fade hook (camera-only '
            'configs have no GT-paste) — nothing to verify here.')
    hook_cfg = fade_cfgs[0]
    switch_epoch = hook_cfg['switch_epoch']

    ds_cfg = cfg.train_dataloader.dataset
    if args.no_cbgs and ds_cfg['type'] == 'CBGSDataset':
        ds_cfg = ds_cfg['dataset']
    print(f'building {ds_cfg["type"]} (indexes the train split, '
          'may take a few minutes) ...', flush=True)
    # CBGSDataset._get_sample_indices() draws its class-balanced resampling
    # with np.random.choice at BUILD time. Without seeding here, --index N
    # points at a different underlying scene in every process, which would
    # silently invalidate any A/B comparison between two configs.
    np.random.seed(args.seed)
    dataset = DATASETS.build(ds_cfg)
    inner = innermost(dataset)
    hook = HOOKS.build(hook_cfg)

    print(f'\nhook under test : {hook_cfg["type"]} '
          f'(switch_epoch={switch_epoch})')
    print(f'wrapper         : {type(dataset).__name__}')
    print(f'inner dataset   : {type(inner).__name__}')
    print(f'wrapper has own .pipeline? {"pipeline" in vars(dataset)}'
          '  <- where the old hook\'s dead attribute landed\n')

    before_names = pipeline_names(inner)
    # match UnifiedObjectSample, UnifiedObjectSampleV2, plain ObjectSample, ...
    paste_names = [n for n in before_names if 'ObjectSample' in n]
    if not paste_names:
        raise SystemExit(f'no GT-paste transform in the pipeline: {before_names}')
    print(f'GT-paste transform: {paste_names[0]}\n')

    results, paths = [], []
    for ep in epochs:
        # exactly what the runner does at the start of each epoch
        hook.before_train_epoch(_StubRunner(dataset, ep))
        names = pipeline_names(inner)
        paste_on = any('ObjectSample' in n for n in names)

        pts, boxes, imgs, l2i = get_sample(dataset, args.index, args.seed)
        p = render_epoch(ep, paste_on, pts, boxes, imgs, l2i, args.cams,
                         cfg_name, args.out, args.index)
        paths.append(p)
        results.append((ep, paste_on, len(boxes), len(pts)))
        print(f'epoch {ep:02d}: paste={"ON " if paste_on else "OFF"}  '
              f'boxes={len(boxes):3d}  points={len(pts):7d}  -> '
              f'{osp.basename(p)}', flush=True)

    after_names = pipeline_names(inner)
    dropped = [t for t in before_names if t not in after_names]

    pre = [r for r in results if r[0] < switch_epoch]
    post = [r for r in results if r[0] >= switch_epoch]

    print(f'\ntransforms dropped: {dropped or "NONE"}')
    if not post:
        # nothing to assert: the requested epochs never reach switch_epoch
        print(f'RESULT: SKIP — no epoch >= switch_epoch ({switch_epoch}); '
              'fade not exercised. Add it to --epochs to test the fade.')
        print(f'{len(paths)} figures in {args.out}')
        return 0

    ok = (dropped == [paste_names[0]]
          and all(r[1] for r in pre) and not any(r[1] for r in post)
          and (not pre or min(r[2] for r in pre) > max(r[2] for r in post)))
    if pre:
        print(f'boxes before switch: {[r[2] for r in pre]}   '
              f'after: {[r[2] for r in post]}')
    print('RESULT:', 'PASS — fade takes effect' if ok else
          'FAIL — GT-paste still active after switch_epoch!')
    print(f'{len(paths)} figures in {args.out}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
