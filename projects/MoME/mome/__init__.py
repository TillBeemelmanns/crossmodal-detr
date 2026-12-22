"""MoME: Resilient Sensor Fusion via Multi-Modal Expert Fusion (CVPR 2025).

Port of https://github.com/konyul/MoME (mmdet3d 0.x, arXiv 2503.19776) to
mmdet3d 1.x.

MoME is built on MEFormer, which is built on CMT, and the lineage is literal:
diffing MoME's 0.x plugin against MEFormer's, the only differences are three
new files and a 4-line change to ``ModalMask3D``. Everything else — MoAD, the
PETR transformer, VoVNet, CPFPN, the coder, the assigner, the pipeline — is
byte-identical. So this project contains only what is new and imports the
rest:

    from projects.CMT.cmt       ->  VoVNet, CPFPN, SPConvVoxelization,
                                    PETRTransformerDecoder(Layer),
                                    PETRMultiheadFlashAttention,
                                    SeparateTaskHead, MultiTaskBBoxCoder,
                                    HungarianAssigner3D, the pipeline, ...
    from projects.MEFormer.*    ->  MOADTransformer (MultiExpert's base),
                                    MEFormerHead (MultiExpertDecoding's base),
                                    FreezeWeightHook

Configs must therefore import all three packages::

    custom_imports = dict(imports=[
        'projects.CMT.cmt', 'projects.MEFormer.meformer', 'projects.MoME.mome'])
"""
from .med import MultiExpertDecoding
from .mome import MoMEDetector
from .multi_expert import MultiExpert
from .transform_3d import MoMEModalMask3D

__all__ = [
    'MoMEDetector', 'MultiExpertDecoding', 'MultiExpert', 'MoMEModalMask3D',
]
