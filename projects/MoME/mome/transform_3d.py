# ------------------------------------------------------------------------
# Copyright (c) 2023 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# Copyright (c) 2025 Konyul Park, Yecheol Kim et al. All Rights Reserved.
# Ported from https://github.com/konyul/MoME (mmdet3d 0.x) to mmdet3d 1.x.
# ------------------------------------------------------------------------
import numpy as np

from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class MoMEModalMask3D(object):
    """CMT's ``ModalMask3D`` that also records WHICH modality it dropped.

    MoME's Adaptive Query Router is trained to recognise sensor failure, so it
    needs a label for the failure it is looking at. This transform emits a
    3-way one-hot ``modalmask`` alongside the usual masking:

    ==================  ============  =====================================
    ``modalmask``       situation     the router should prefer
    ==================  ============  =====================================
    ``[1, 0, 0]``       both sensors  the ``fused`` expert
    ``[0, 1, 0]``       images zeroed the ``bev`` (LiDAR-only) expert
    ``[0, 0, 1]``       points zeroed the ``img`` (camera-only) expert
    ==================  ============  =====================================

    So index *i* of ``modalmask`` names the expert to use, which is why it
    lines up with ``modalities=['fused', 'bev', 'img']`` in the config — the
    router's ``argmax`` indexes that list directly. (Upstream's inline comment
    reads ``# clean lidar drop camera drop``, which labels the same three
    slots by the *sensor that failed* rather than by the expert that should
    take over; the tensor values are identical either way.)

    ``modalmask`` only reaches the model if it is listed in
    ``Pack3DDetInputs(meta_keys=...)`` — see the MoME configs.

    Registered under a distinct name so CMT's ``ModalMask3D`` is unchanged.
    """

    def __init__(self, mode='test', mask_modal='image', **kwargs):
        assert mode in ('train', 'test')
        assert mask_modal in ('image', 'points')
        self.mode = mode
        self.mask_modal = mask_modal

    def __call__(self, input_dict):
        input_dict['modalmask'] = [1, 0, 0]
        if self.mode == 'test':
            # NOTE: upstream leaves modalmask at [1, 0, 0] here even when it
            # zeroes a sensor, and this port keeps that. It is provably inert:
            # the label is only read to build the router's training loss, and
            # the router itself is driven by the features, not by this key.
            if self.mask_modal == 'image':
                input_dict['img'] = [0. * item for item in input_dict['img']]
            if self.mask_modal == 'points':
                input_dict['points'].tensor = input_dict['points'].tensor * 0.0
        else:
            seed = np.random.rand()
            if seed > 0.75:
                input_dict['img'] = [0. * item for item in input_dict['img']]
                input_dict['modalmask'] = [0, 1, 0]
            elif seed > 0.5:
                input_dict['points'].tensor = input_dict['points'].tensor * 0.0
                input_dict['modalmask'] = [0, 0, 1]
        return input_dict

    def __repr__(self):
        return f'{self.__class__.__name__}(mode={self.mode}, ' \
               f'mask_modal={self.mask_modal})'
