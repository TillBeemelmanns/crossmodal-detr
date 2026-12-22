# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# Copyright (c) 2024 Juhan Cha, Minseok Joo et al. All Rights Reserved.
# Ported from https://github.com/hanchaa/MEFormer (mmdet3d 0.x) to
# mmdet3d 1.x, matching the CMT port in projects/CMT/.
# ------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence
from mmengine.model import BaseModule, xavier_init

from mmdet3d.registry import MODELS


@MODELS.register_module()
class MOADTransformer(BaseModule):
    """Modality-Agnostic Decoding (MoAD), the core of MEFormer.

    CMT's ``CmtTransformer`` runs its decoder once, over the concatenation of
    the BEV and RV token sets. MoAD runs the *same* decoder (shared weights)
    several times, once per entry of ``modalities``, each time over a
    different memory:

    ==========  ==========================  ==============================
    modality    memory (key/value)          query embedding
    ==========  ==========================  ==============================
    ``fused``   BEV tokens + RV tokens      ``bev_query + rv_query``
    ``bev``     BEV tokens only             ``bev_query``
    ``img``     RV tokens only              ``rv_query``
    ==========  ==========================  ==============================

    Training uses all three so the decoder cannot become dependent on either
    sensor; inference normally uses only ``fused`` (the ``modalities`` dict on
    the head selects per phase). Losses are supervised separately per
    modality, which is what makes the model degrade gracefully when a sensor
    drops out.

    Two extras over ``CmtTransformer``:

    - ``use_type_embed``: a learned per-modality vector added to the query
      embedding, so the shared decoder can tell which memory it is reading.
    - ``use_cam_embed``: encodes each camera's img2lidar matrix and modulates
      the RV *values* with it. Only ever applied on the ``img`` path (on the
      ``fused`` path the RV values are left alone), which is upstream
      behaviour, not an oversight.

    Note the RV feature layout differs from upstream: ``CmtDetector``
    (1.x) hands the head ``[B, N, C, H, W]``, while the 0.x code passed
    ``[B*N, C, H, W]``. The rearrange patterns below account for that; the
    resulting token order ``(v h w)`` is identical.
    """

    def __init__(self,
                 use_type_embed=True,
                 use_cam_embed=False,
                 encoder=None,
                 decoder=None,
                 init_cfg=None,
                 cross=False):
        super(MOADTransformer, self).__init__(init_cfg=init_cfg)

        if encoder is not None:
            self.encoder = build_transformer_layer_sequence(encoder)
        else:
            self.encoder = None
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = self.decoder.embed_dims
        self.use_type_embed = use_type_embed
        self.use_cam_embed = use_cam_embed

        if self.use_type_embed:
            self.bev_type_embed = nn.Parameter(torch.randn(self.embed_dims))
            self.rv_type_embed = nn.Parameter(torch.randn(self.embed_dims))
        else:
            self.bev_type_embed = None
            self.rv_type_embed = None

        if self.use_cam_embed:
            self.cam_embed = nn.Sequential(
                nn.Conv1d(16, self.embed_dims, kernel_size=1),
                nn.BatchNorm1d(self.embed_dims),
                nn.Conv1d(self.embed_dims, self.embed_dims, kernel_size=1),
                nn.BatchNorm1d(self.embed_dims),
                nn.Conv1d(self.embed_dims, self.embed_dims, kernel_size=1),
                nn.BatchNorm1d(self.embed_dims)
            )
        else:
            self.cam_embed = None

        self.cross = cross

    def init_weights(self):
        # follow the official DETR to init parameters.
        # `m.weight is not None` matters: several stdlib modules expose a
        # `weight` that defaults to None (nn.CrossEntropyLoss' class weights,
        # LayerNorm with elementwise_affine=False, ...). Without the guard,
        # registering any of them as a submodule crashes the run at startup
        # with `'NoneType' object has no attribute 'dim'` -- and only in
        # training, since init_weights never runs on the test path.
        for m in self.modules():
            if getattr(m, 'weight', None) is not None and m.weight.dim() > 1:
                xavier_init(m, distribution='uniform')
        self._is_init = True

    def forward(self, x, x_img, bev_query_embed, rv_query_embed, bev_pos_embed,
                rv_pos_embed, img_metas, attn_masks=None, modalities=None,
                reg_branch=None):
        """
        Args:
            x (Tensor): BEV features, ``[bs, c, h, w]``.
            x_img (Tensor): RV features, ``[bs, v, c, h, w]``.
            bev_query_embed (Tensor): ``[bs, num_query, c]``.
            rv_query_embed (Tensor): ``[bs, num_query, c]``.
            bev_pos_embed (Tensor): ``[h*w, c]``.
            rv_pos_embed (Tensor): ``[bs*v, h, w, c]``.
            modalities (list[str]): subset of ``fused`` / ``bev`` / ``img``.

        Returns:
            list[Tensor]: one ``[num_layers, bs, num_query, c]`` per modality,
            in the order given by ``modalities``.
        """
        bs, c, h, w = x.shape
        bev_memory = rearrange(x, "bs c h w -> (h w) bs c")
        rv_memory = rearrange(x_img, "bs v c h w -> (v h w) bs c", bs=bs)

        bev_pos_embed = bev_pos_embed.unsqueeze(1).repeat(1, bs, 1)
        rv_pos_embed = rearrange(rv_pos_embed, "(bs v) h w c -> (v h w) bs c", bs=bs)

        if self.use_type_embed:
            bev_query_embed = bev_query_embed + self.bev_type_embed
            rv_query_embed = rv_query_embed + self.rv_type_embed

        if self.use_cam_embed:
            imgs2lidars = np.stack([np.linalg.inv(meta['lidar2img']) for meta in img_metas])
            imgs2lidars = torch.from_numpy(imgs2lidars).float().to(x.device)
            imgs2lidars = imgs2lidars.flatten(-2).permute(0, 2, 1)
            imgs2lidars = self.cam_embed(imgs2lidars)
            imgs2lidars = imgs2lidars.permute(0, 2, 1).reshape(-1, self.embed_dims, 1, 1)
            imgs2lidars = imgs2lidars.repeat(1, 1, *x_img.shape[-2:])
            imgs2lidars = rearrange(imgs2lidars, '(bs v) c hh ww -> (v hh ww) bs c', bs=bs)

        out_decs = []
        for modality in modalities:
            if modality == "fused":
                memory = torch.cat([bev_memory, rv_memory], dim=0)
                pos_embed = torch.cat([bev_pos_embed, rv_pos_embed], dim=0)
                memory_v = memory
                query_embed = bev_query_embed + rv_query_embed
            elif modality == "bev":
                memory, pos_embed = bev_memory, bev_pos_embed
                memory_v = memory
                query_embed = bev_query_embed
            else:
                memory, pos_embed = rv_memory, rv_pos_embed
                memory_v = memory
                if self.cam_embed is not None:
                    memory_v = memory_v * imgs2lidars
                query_embed = rv_query_embed

            query_embed = query_embed.transpose(0, 1)  # -> [num_query, bs, dim]
            target = torch.zeros_like(query_embed)

            # out_dec: [num_layers, num_query, bs, dim]
            out_dec = self.decoder(
                query=target,
                key=memory,
                value=memory_v,
                query_pos=query_embed,
                key_pos=pos_embed,
                attn_masks=[attn_masks, None],
                reg_branch=reg_branch,
            )
            out_decs.append(out_dec.transpose(1, 2))

        return out_decs
