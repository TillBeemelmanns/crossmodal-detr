# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# Copyright (c) 2025 Konyul Park, Yecheol Kim et al. All Rights Reserved.
# Ported from https://github.com/konyul/MoME (mmdet3d 0.x, CVPR 2025).
# ------------------------------------------------------------------------
from mmdet3d.registry import MODELS

from projects.CMT.cmt.cmt import CmtDetector


@MODELS.register_module()
class MoMEDetector(CmtDetector):
    """MoME detector.

    Diffed against upstream ``MoME``: it is CMT's detector with the class
    renamed (upstream's copy even keeps CMT's unused imports). All of MoME
    lives in the head and the transformer, so this is a subclass and inherits
    the CMT port's ``fp32_head`` / ``fp32_pts_encoders`` / ``freeze_modules``.

    Upstream also threads ``points`` through to the head, solely to feed a
    ``visualize_queries`` debug helper that is never called; not ported.
    """
