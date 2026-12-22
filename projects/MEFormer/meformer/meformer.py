# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# Copyright (c) 2024 Juhan Cha, Minseok Joo et al. All Rights Reserved.
# Ported from https://github.com/hanchaa/MEFormer (mmdet3d 0.x) to
# mmdet3d 1.x, on top of the CMT port in projects/CMT/.
# ------------------------------------------------------------------------
from mmdet3d.registry import MODELS

from projects.CMT.cmt.cmt import CmtDetector


@MODELS.register_module()
class MEFormerDetector(CmtDetector):
    """MEFormer / MoAD detector.

    Diffed against upstream ``MEFormerDetector``: it is CMT's detector with
    the class renamed — same voxelization, same GridMask, same image/point
    feature extraction, same test path. Everything modality-agnostic lives in
    the head and the transformer, not here.

    So this is a subclass rather than a copy, and it inherits the fixes the
    CMT port needed for 1.x and for reproducing the paper numbers:

    - ``fp32_head`` / ``fp32_pts_encoders``: the fp32 exclusions upstream
      expresses as ``CustomFp16OptimizerHook(custom_fp16=dict(
      pts_voxel_encoder=False, pts_middle_encoder=False, pts_bbox_head=False))``
      — the same three modules, done through AMP autocast instead of a
      custom hook.
    - ``freeze_modules``: freeze whole sub-modules by name AND keep them in
      eval mode.
    - camera-only / LiDAR-only tolerant ``extract_feat`` and ``loss``.
    """
