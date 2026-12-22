"""MEFormer: Modality-Agnostic Decoding + Proximity-based Modality Ensemble.

Port of https://github.com/hanchaa/MEFormer (mmdet3d 0.x, arXiv 2407.19156)
to mmdet3d 1.x.

MEFormer shares most of its code with CMT upstream, so this package contains
only what is new and imports the rest from the CMT package:

    from projects.CMT.cmt  ->  VoVNet, CPFPN, SPConvVoxelization, GridMask,
                               PETRTransformerDecoder(Layer),
                               PETRMultiheadFlashAttention, SeparateTaskHead,
                               MultiTaskBBoxCoder, HungarianAssigner3D,
                               BBox3DL1Cost, FocalLossCost, GTPasteFadeHook,
                               UnifiedDataBaseSampler, and the whole
                               transform_3d pipeline (UnifiedObjectSample,
                               ResizeCropFlipImage, GlobalRotScaleTransAll,
                               CustomRandomFlip3D, ...)

Configs must therefore import BOTH packages::

    custom_imports = dict(imports=['projects.CMT.cmt', 'projects.MEFormer.meformer'])
"""
from .hooks import FreezeWeightHook
from .meformer import MEFormerDetector
from .meformer_head import MEFormerHead
from .moad_transformer import MOADTransformer
from .pme_transformer import PMETransformer

__all__ = [
    'MEFormerDetector', 'MEFormerHead', 'MOADTransformer', 'PMETransformer',
    'FreezeWeightHook',
]
