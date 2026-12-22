"""UnifiedObjectSampleV2 — improved image compositing for multimodal GT-paste.

``UnifiedObjectSample`` (a faithful port of the original CMT/UVTR transform)
is left untouched; this subclass changes ONLY how the sampled image crops are
composited, so the two can be compared directly on the same scene.

Properties of the original compositing that V2 changes:

1. ``cv2.resize(img_crop, box_wh)`` stretches the crop to whatever aspect
   ratio the *target* projected box happens to have, so pasted cars/pedestrians
   come out squashed or elongated.
2. The paste is a filled axis-aligned rectangle spanning the whole projected
   3D box, which contains a lot of background around the object. Objects are
   painted far->near, so a nearer box overwrites a farther one *including all
   that background* — the "boxes blocking each other" artefact.
3. ``mixup_rate=0.5`` blends every crop 50/50 with the background, including
   the re-stitched REAL objects, leaving everything semi-transparent.
4. Hard rectangle edges leave visible seams.

What V2 does instead:

* **Near->far painting with a per-pixel z-buffer.** A pixel is written only if
  the object is nearer than whatever already claimed it, so a farther object
  fills only the gaps a nearer one left, instead of the nearer object being
  clobbered by a later rectangle. Occlusion becomes correct at pixel level
  rather than rectangle level.
* **Aspect-preserving fit.** The crop is scaled by ``min(bw/cw, bh/ch)`` and
  centred in the target box, so it keeps its shape and covers less
  surrounding background.
* **Occlusion-aware skipping.** Because we paint near->far, everything already
  painted is nearer; if more than ``max_occluded_frac`` of the target box is
  already claimed, the crop is skipped entirely (its LiDAR points are still
  pasted — same contract as ``img_crop_filter``).
* **Minimum on-screen size.** Crops whose fitted size is under
  ``min_paste_px`` are skipped rather than pasted as unreadable specks.
* **Feathered edges** over ``feather_px`` pixels to remove the hard seams.
* **Real objects are restored at full strength** (no mixup). They are genuine
  image content; blending them 50/50 with a pasted crop on top is what made
  real objects look ghostly. ``mixup_rate`` still applies to sampled crops.

Everything else — which objects get sampled, the LiDAR-point handling, the
``modify_points`` bookkeeping — is inherited unchanged.
"""
import cv2
import numpy as np

from mmdet3d.registry import TRANSFORMS

from .transform_3d import UnifiedObjectSample


@TRANSFORMS.register_module()
class UnifiedObjectSampleV2(UnifiedObjectSample):
    """See module docstring. Drop-in replacement for UnifiedObjectSample.

    Args:
        feather_px (int): width of the alpha ramp at the pasted region's
            border. 0 disables feathering. Defaults to 3.
        max_occluded_frac (float): skip a sampled crop when more than this
            fraction of its target box is already covered by nearer objects.
            Defaults to 0.6.
        min_paste_px (int): skip a sampled crop whose fitted width or height
            would be below this. Defaults to 8.
        preserve_aspect (bool): centre-fit the crop instead of stretching it.
            Defaults to True.
        restore_raw_full (bool): re-stitch real objects at full alpha instead
            of blending them with ``mixup_rate``. Defaults to True.
    """

    def __init__(self,
                 *args,
                 feather_px=3,
                 max_occluded_frac=0.6,
                 min_paste_px=8,
                 preserve_aspect=True,
                 restore_raw_full=True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.feather_px = int(feather_px)
        self.max_occluded_frac = float(max_occluded_frac)
        self.min_paste_px = int(min_paste_px)
        self.preserve_aspect = bool(preserve_aspect)
        self.restore_raw_full = bool(restore_raw_full)

    @staticmethod
    def _feather(h, w, px):
        """Linear alpha ramp from the border inwards (1.0 in the interior)."""
        if px <= 0:
            return np.ones((h, w), dtype=np.float32)
        dy = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
        dx = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
        d = np.minimum(dy[:, None], dx[None, :])
        return np.clip((d + 1.0) / float(px), 0.0, 1.0)

    def unified_sample(self, imgs, lidar2img, points, points_idx, bboxes_3d,
                       sampled_img, sampled_num):
        bboxes_3d = np.concatenate(
            [bboxes_3d, np.ones_like(bboxes_3d[..., :1])], -1)
        is_raw = np.ones(len(bboxes_3d))
        is_raw[-sampled_num:] = 0
        is_raw = is_raw.astype(bool)
        raw_num = len(is_raw) - sampled_num
        points_3d = points[:, :4].copy()
        points_3d[:, -1] = 1
        points_keep = np.ones(len(points_3d)).astype(bool)
        new_imgs = imgs

        assert len(imgs) == len(lidar2img) and len(sampled_img) == sampled_num
        for _idx, (_img, _lidar2img) in enumerate(zip(imgs, lidar2img)):
            coord_img = bboxes_3d @ _lidar2img.T
            coord_img[..., :2] /= coord_img[..., 2, None]
            depth = coord_img[..., 2]
            img_mask = (depth > 0).all(axis=-1)
            img_count = img_mask.nonzero()[0]
            if img_mask.sum() == 0:
                continue
            depth = depth.mean(1)[img_mask]
            coord_img = coord_img[..., :2][img_mask]
            minxy = np.min(coord_img, axis=-2)
            maxxy = np.max(coord_img, axis=-2)
            bbox = np.concatenate([minxy, maxxy], axis=-1).astype(int)
            bbox[:, 0::2] = np.clip(bbox[:, 0::2], 0, _img.shape[1] - 1)
            bbox[:, 1::2] = np.clip(bbox[:, 1::2], 0, _img.shape[0] - 1)
            img_mask = ((bbox[:, 2:] - bbox[:, :2]) > 1).all(axis=-1)
            if img_mask.sum() == 0:
                continue
            depth = depth[img_mask]

            # NEAR -> FAR (the reverse of the original), so that everything
            # already painted is nearer; combined with the z-buffer this makes
            # occlusion correct and lets us measure how blocked a crop is.
            paste_order = depth.argsort()
            img_count = img_count[img_mask][paste_order]
            bbox = bbox[img_mask][paste_order]
            depth_sorted = depth[paste_order]

            paste_mask = -255 * np.ones(_img.shape[:2], dtype=np.int64)
            fg_mask = np.zeros(_img.shape[:2], dtype=np.int64)
            zbuf = np.full(_img.shape[:2], np.inf, dtype=np.float32)
            # pristine copy: real objects must be restored from the ORIGINAL
            # pixels, not from an image that already has crops pasted on it
            orig = _img.copy()

            for _count, _box, _d in zip(img_count, bbox, depth_sorted):
                x1, y1, x2, y2 = int(_box[0]), int(_box[1]), int(_box[2]), int(_box[3])
                bw, bh = x2 - x1, y2 - y1
                if bw <= 1 or bh <= 1:
                    continue

                if is_raw[_count]:
                    src = orig[y1:y2, x1:x2]
                    tx1, ty1, tx2, ty2 = x1, y1, x2, y2
                    alpha_scale = (1.0 if self.restore_raw_full
                                   else (self.mixup_rate
                                         if self.mixup_rate >= 0 else 1.0))
                else:
                    crop = sampled_img[_count - raw_num]
                    if len(crop) == 0:
                        continue
                    # how much of this box is already taken by nearer objects
                    claimed = np.isfinite(zbuf[y1:y2, x1:x2])
                    if claimed.mean() > self.max_occluded_frac:
                        continue
                    ch, cw = crop.shape[:2]
                    if ch < 1 or cw < 1:
                        continue
                    if self.preserve_aspect:
                        s = min(bw / float(cw), bh / float(ch))
                        nw, nh = max(1, int(round(cw * s))), max(1, int(round(ch * s)))
                    else:
                        nw, nh = bw, bh
                    if min(nw, nh) < self.min_paste_px:
                        continue
                    src = cv2.resize(crop, (nw, nh))
                    ox, oy = x1 + (bw - nw) // 2, y1 + (bh - nh) // 2
                    tx1, ty1, tx2, ty2 = ox, oy, ox + nw, oy + nh
                    alpha_scale = (self.mixup_rate
                                   if self.mixup_rate >= 0 else 1.0)

                sub_z = zbuf[ty1:ty2, tx1:tx2]
                vis = sub_z > _d          # only where nothing nearer is drawn
                if not vis.any():
                    continue
                h, w = vis.shape
                alpha = (self._feather(h, w, self.feather_px)
                         * vis.astype(np.float32) * alpha_scale)

                dst = _img[ty1:ty2, tx1:tx2].astype(np.float32)
                a3 = alpha[..., None]
                blended = dst * (1.0 - a3) + src.astype(np.float32)[:h, :w] * a3
                _img[ty1:ty2, tx1:tx2] = blended.astype(_img.dtype)

                wrote = vis
                sub_z[wrote] = _d
                paste_mask[ty1:ty2, tx1:tx2][wrote] = _count
                if is_raw[_count]:
                    fg_mask[ty1:ty2, tx1:tx2][wrote] = 1

            new_imgs[_idx] = _img

            # identical to the parent: decide which raw points to keep
            if self.modify_points:
                points_img = points_3d @ _lidar2img.T
                points_img[:, :2] /= points_img[:, 2, None]
                depth = points_img[:, 2]
                img_mask = depth > 0
                if img_mask.sum() == 0:
                    continue
                img_mask = (points_img[:, 0] > 0) & (points_img[:, 0] < _img.shape[1]) & \
                           (points_img[:, 1] > 0) & (points_img[:, 1] < _img.shape[0]) & img_mask
                points_img = points_img[img_mask].astype(int)
                new_mask = paste_mask[points_img[:, 1], points_img[:, 0]] == (points_idx[img_mask] + raw_num)
                raw_fg = (fg_mask == 1) & (paste_mask >= 0) & (paste_mask < raw_num)
                raw_bg = (fg_mask == 0) & (paste_mask < 0)
                raw_mask = raw_fg[points_img[:, 1], points_img[:, 0]] | raw_bg[points_img[:, 1], points_img[:, 0]]
                keep_mask = new_mask | raw_mask
                points_keep[img_mask] = points_keep[img_mask] & keep_mask

        return new_imgs, points_keep

    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'sample_2d={self.sample_2d}, mixup_rate={self.mixup_rate}, '
                f'feather_px={self.feather_px}, '
                f'max_occluded_frac={self.max_occluded_frac}, '
                f'min_paste_px={self.min_paste_px}, '
                f'preserve_aspect={self.preserve_aspect}, '
                f'restore_raw_full={self.restore_raw_full})')
