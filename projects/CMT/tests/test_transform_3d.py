"""Tests for the CMT LiDAR-camera 3D augmentations.

These tests are data-free: they build a synthetic scene (points, 3D boxes and
6-camera calibration) and check the core invariant that makes the augmentations
correct for a fusion model:

    After a 3D-scene augmentation, a LiDAR point must project to the *same*
    pixel as before, because both the point cloud / boxes AND the camera
    extrinsics (``lidar2cam``) are transformed consistently.

Formally, with ``lidar2img = cam2img @ lidar2cam`` (exactly how the CMT
detector rebuilds it in ``add_lidar2img``)::

    lidar2img_new @ [p_transformed; 1] == lidar2img_old @ [p_original; 1]

Run with either::

    pytest projects/CMT/tests/test_transform_3d.py
    python  projects/CMT/tests/test_transform_3d.py
"""
import copy
import os
import sys

# make the repo root importable so ``projects.CMT.cmt`` resolves regardless of
# how this file is launched (pytest, ``python file.py`` from any cwd, ...).
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

import numpy as np
import torch

from mmdet3d.registry import TRANSFORMS
from mmdet3d.structures import LiDARInstance3DBoxes, LiDARPoints

import projects.CMT.cmt  # noqa: F401  (registers the custom transforms)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _make_lidar2cam(n_cams=6, seed=0):
    """Build plausible lidar->cam extrinsics: a rotation + a translation."""
    rng = np.random.RandomState(seed)
    mats = []
    for _ in range(n_cams):
        # random rotation via QR of a random matrix
        q, _ = np.linalg.qr(rng.randn(3, 3))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        t = rng.uniform(-2, 2, size=3)
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = q
        m[:3, 3] = t
        mats.append(m.tolist())  # nested lists, as the real pipeline provides
    return mats


def _make_cam2img(n_cams=6):
    k = np.array([[1266.4, 0.0, 816.3],
                  [0.0, 1266.4, 491.5],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return [k.copy().tolist() for _ in range(n_cams)]


def _lidar2img(cam2img, lidar2cam):
    """Replicates CmtDetector.add_lidar2img: viewpad(cam2img) @ lidar2cam."""
    out = []
    for k, ext in zip(cam2img, lidar2cam):
        k = np.asarray(k, dtype=np.float64)
        ext = np.asarray(ext, dtype=np.float64)
        viewpad = np.eye(4, dtype=np.float64)
        viewpad[:k.shape[0], :k.shape[1]] = k
        out.append(viewpad @ ext)
    return out


def _project(lidar2img, pts_xyz):
    """Project Nx3 lidar points to homogeneous image coords for each camera."""
    n = pts_xyz.shape[0]
    homo = np.concatenate([pts_xyz, np.ones((n, 1))], axis=1)  # Nx4
    return np.stack([homo @ np.asarray(m).T for m in lidar2img], axis=0)


def _make_input(seed=0):
    rng = np.random.RandomState(seed)
    # float64 throughout so the invariant check is not masked by float32 noise
    pts = rng.uniform(-30, 30, size=(200, 5)).astype(np.float64)
    pts[:, 2] = rng.uniform(-3, 1, size=200)  # z
    points = LiDARPoints(torch.from_numpy(pts), points_dim=5)

    # 9-dim lidar boxes: x, y, z, dx, dy, dz, yaw, vx, vy
    n_box = 8
    box = np.zeros((n_box, 9), dtype=np.float64)
    box[:, 0] = rng.uniform(-30, 30, n_box)
    box[:, 1] = rng.uniform(-30, 30, n_box)
    box[:, 2] = rng.uniform(-2, 0, n_box)
    box[:, 3:6] = rng.uniform(1, 5, size=(n_box, 3))
    box[:, 6] = rng.uniform(-np.pi, np.pi, n_box)
    box[:, 7:9] = rng.uniform(-2, 2, size=(n_box, 2))
    gt = LiDARInstance3DBoxes(torch.from_numpy(box), box_dim=9)

    return dict(
        points=points,
        gt_bboxes_3d=gt,
        gt_labels_3d=np.zeros(n_box, dtype=np.int64),
        lidar2cam=_make_lidar2cam(seed=seed),
        cam2img=_make_cam2img(),
        box_type_3d=LiDARInstance3DBoxes,
    )


def _check_projection_invariant(before, after, tol=0.1):
    """Points/boxes must project to the same pixel before & after augmentation.

    This verifies the invariant that makes the augmentation correct for a fusion
    model: ``lidar2img_new @ [p_new; 1]`` and ``lidar2img_old @ [p_old; 1]``
    land on the same pixel. We measure the reprojection error in *pixels* for
    points safely in front of a camera (``z > 1 m``); the residual is bounded by
    float32 precision (mmdet3d stores points/boxes as float32), well below one
    pixel.
    """
    l2i_old = _lidar2img(before['cam2img'], before['lidar2cam'])
    l2i_new = _lidar2img(after['cam2img'], after['lidar2cam'])

    worst = 0.0
    for name, key in (('points', 'points'), ('box centers', 'gt_bboxes_3d')):
        if key == 'points':
            p0 = before[key].tensor[:, :3].numpy()
            p1 = after[key].tensor[:, :3].numpy()
        else:
            p0 = before[key].gravity_center.numpy()
            p1 = after[key].gravity_center.numpy()

        proj0 = _project(l2i_old, p0)  # (cam, N, 4)
        proj1 = _project(l2i_new, p1)

        z0 = proj0[..., 2]
        valid = z0 > 2.0  # in front of the camera, safe from the u=x/z blow-up
        if not valid.any():
            continue
        uv0 = proj0[..., :2] / proj0[..., 2:3]
        uv1 = proj1[..., :2] / proj1[..., 2:3]
        max_err = np.abs(uv0[valid] - uv1[valid]).max()
        worst = max(worst, max_err)
        assert max_err < tol, \
            f'{name}: reprojection error {max_err:.2e}px exceeds tol {tol}px'
    return worst


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_global_rot_scale_trans_all_projection_invariant():
    t = TRANSFORMS.build(dict(
        type='GlobalRotScaleTransAll',
        rot_range=[-0.785, 0.785],
        scale_ratio_range=[0.9, 1.1],
        translation_std=[0.5, 0.5, 0.5]))
    for seed in range(5):
        d = _make_input(seed)
        before = dict(
            points=copy.deepcopy(d['points']),
            gt_bboxes_3d=copy.deepcopy(d['gt_bboxes_3d']),
            lidar2cam=copy.deepcopy(d['lidar2cam']),
            cam2img=copy.deepcopy(d['cam2img']))
        out = t(d)
        _check_projection_invariant(before, out)


def test_custom_random_flip3d_projection_invariant():
    # force each flip combination deterministically
    combos = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0)]
    for h, v in combos:
        t = TRANSFORMS.build(dict(
            type='CustomRandomFlip3D', sync_2d=False,
            flip_ratio_bev_horizontal=h, flip_ratio_bev_vertical=v))
        for seed in range(3):
            d = _make_input(seed)
            before = dict(
                points=copy.deepcopy(d['points']),
                gt_bboxes_3d=copy.deepcopy(d['gt_bboxes_3d']),
                lidar2cam=copy.deepcopy(d['lidar2cam']),
                cam2img=copy.deepcopy(d['cam2img']))
            out = t(d)
            # sanity: the requested flips actually happened
            assert out['pcd_horizontal_flip'] == bool(h)
            assert out['pcd_vertical_flip'] == bool(v)
            _check_projection_invariant(before, out)


def test_combined_pipeline_projection_invariant():
    rot = TRANSFORMS.build(dict(
        type='GlobalRotScaleTransAll',
        rot_range=[-0.785, 0.785], scale_ratio_range=[0.9, 1.1],
        translation_std=[0.5, 0.5, 0.5]))
    flip = TRANSFORMS.build(dict(
        type='CustomRandomFlip3D', sync_2d=False,
        flip_ratio_bev_horizontal=0.5, flip_ratio_bev_vertical=0.5))
    np.random.seed(123)
    for seed in range(5):
        d = _make_input(seed)
        before = dict(
            points=copy.deepcopy(d['points']),
            gt_bboxes_3d=copy.deepcopy(d['gt_bboxes_3d']),
            lidar2cam=copy.deepcopy(d['lidar2cam']),
            cam2img=copy.deepcopy(d['cam2img']))
        out = flip(rot(d))
        _check_projection_invariant(before, out)


def test_identity_leaves_extrinsics_unchanged():
    t = TRANSFORMS.build(dict(
        type='GlobalRotScaleTransAll',
        rot_range=[0.0, 0.0], scale_ratio_range=[1.0, 1.0],
        translation_std=[0.0, 0.0, 0.0]))
    d = _make_input(0)
    before = copy.deepcopy(d['lidar2cam'])
    out = t(d)
    for a, b in zip(before, out['lidar2cam']):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-9)


def test_boxes_and_points_move_together():
    """A point placed at a box center must remain at that box's center."""
    t = TRANSFORMS.build(dict(
        type='GlobalRotScaleTransAll',
        rot_range=[-0.785, 0.785], scale_ratio_range=[0.9, 1.1],
        translation_std=[0.5, 0.5, 0.5]))
    d = _make_input(0)
    centers = d['gt_bboxes_3d'].gravity_center.numpy()
    extra = np.zeros((centers.shape[0], 5), dtype=np.float32)
    extra[:, :3] = centers
    # append box centers as points so they undergo the same transform
    d['points'] = LiDARPoints(
        torch.from_numpy(np.concatenate(
            [d['points'].tensor.numpy(), extra], axis=0)), points_dim=5)
    n_pts = d['points'].tensor.shape[0]
    out = t(d)
    moved_centers = out['points'].tensor[n_pts - centers.shape[0]:, :3].numpy()
    new_box_centers = out['gt_bboxes_3d'].gravity_center.numpy()
    assert np.allclose(moved_centers, new_box_centers, atol=1e-4)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    passed = 0
    for fn in tests:
        fn()
        print(f'  PASS  {fn.__name__}')
        passed += 1
    print(f'\n{passed}/{len(tests)} tests passed.')
