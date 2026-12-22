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
import copy

import torch
import torch.nn as nn
from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence
from mmengine.model import BaseModule, xavier_init

from mmdet3d.registry import MODELS

from projects.CMT.cmt.cmt_head import pos2embed


@MODELS.register_module()
class PMETransformer(BaseModule):
    """Proximity-based Modality Ensemble (PME) — stage 2 of MEFormer.

    MoAD leaves three sets of queries, one decoded per modality. PME fuses
    them with a single extra cross-attention layer:

    - **query**: the ``fused`` queries (after a per-modality linear+LN proj).
    - **key/value**: the concatenation of *all* modalities' queries.
    - **positional encoding**: a sinusoidal embedding of each query's
      predicted BEV centre, not of a learned index — so "position" here means
      where in the scene the query landed.
    - **attention bias**: the pairwise L2 distance between predicted centres,
      affinely rescaled by two learned scalars ``dist_scaler`` / ``dist_bias``
      and *added* to the attention logits. This is the "proximity" term: a
      fused query preferentially attends to same-object detections from the
      other modalities. Sign is learned, so the model decides whether close
      means attend-more or attend-less.

    Its own ``task_heads`` re-predict the boxes from the ensembled queries;
    the centre/height offsets are added to the same ``reference`` points the
    MoAD stage used (sliced down to the fused queries), so the residual
    parameterisation is unchanged.

    Trained for 6 epochs on top of a finished MoAD checkpoint with everything
    else frozen (``FreezeWeightHook``) — see the meformer_* configs.
    """

    def __init__(self,
                 decoder=None,
                 heads=None,
                 separate_head=None,
                 num_classes=None,
                 init_cfg=None):
        super(PMETransformer, self).__init__(init_cfg=init_cfg)
        self.dist_scaler = nn.Parameter(torch.randn(1), requires_grad=True)
        self.dist_bias = nn.Parameter(torch.randn(1), requires_grad=True)

        self.decoder = build_transformer_layer_sequence(decoder)

        self.embed_dims = self.decoder.embed_dims
        self.num_layers = decoder["num_layers"]
        self.num_heads = decoder["transformerlayers"]["attn_cfgs"][0]["num_heads"]
        self.box_pos_embedding = nn.Sequential(
            nn.Linear(self.embed_dims * 2, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims)
        )
        self.modality_proj = nn.ModuleDict({
            "fused": nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.LayerNorm(self.embed_dims)
            ),
            "bev": nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.LayerNorm(self.embed_dims)
            ),
            "img": nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.LayerNorm(self.embed_dims)
            )
        })

        self.task_heads = nn.ModuleList()
        for num_cls in num_classes:
            task_heads_cfg = copy.deepcopy(heads)
            task_heads_cfg.update(dict(cls_logits=(num_cls, 2)))
            separate_head_cfg = copy.deepcopy(separate_head)
            separate_head_cfg.update(
                in_channels=self.embed_dims,
                heads=task_heads_cfg, num_cls=num_cls,
                groups=decoder['num_layers']
            )
            self.task_heads.append(MODELS.build(separate_head_cfg))

    def init_weights(self):
        # follow the official DETR to init parameters. Deliberately only the
        # decoder: re-initialising modality_proj / box_pos_embedding here
        # would also be harmless, but this mirrors upstream exactly.
        for m in self.decoder.modules():
            if hasattr(m, 'weight') and m.weight.dim() > 1:
                xavier_init(m, distribution='uniform')

        self._is_init = True

    def forward(self,
                x,
                reference,
                outs,
                modalities,
                num_queries_per_modality,
                task_id,
                pc_range,
                attn_masks=None):
        """
        Args:
            x (Tensor): MoAD decoder output, ``[num_layers, bs, sum(nq), c]``.
            reference (Tensor): ``[bs, sum(nq), 3]`` inverse-sigmoid refs.
            outs (dict): MoAD task-head output for this task, values
                ``[num_layers, bs, sum(nq), *]`` — only ``center`` is read.
            modalities (list[str]): order of the concatenated query blocks.
            num_queries_per_modality (list[int]): block sizes.
            task_id (int): which task head to use.
            pc_range (Tensor): the point cloud range, on device.
            attn_masks (Tensor | None): the DN attention mask,
                ``[tgt, tgt]`` bool, or None outside training.

        Returns:
            dict: the ensembled task-head output, values
            ``[num_layers_pme, bs, nq_fused, *]``.
        """
        fused_idx = modalities.index("fused")

        x = x[-1].transpose(0, 1)  # last decoder layer -> [sum(nq), bs, c]
        x = list(x.split(num_queries_per_modality, dim=0))
        x_proj = []

        for i, modality in enumerate(modalities):
            x_proj.append(self.modality_proj[modality](x[i]))

        target = x_proj[fused_idx]
        memory = torch.cat(x_proj, dim=0)

        center = outs["center"][-1]

        box_pos_embed = pos2embed(center, self.embed_dims)
        box_pos_embed = self.box_pos_embedding(box_pos_embed).transpose(0, 1)
        box_pos_embed = list(box_pos_embed.split(num_queries_per_modality, dim=0))

        query_box_pos_embed = box_pos_embed[fused_idx]
        key_box_pos_embed = torch.cat(box_pos_embed, dim=0)

        center = list(center.split(num_queries_per_modality, dim=1))
        center_q = center[fused_idx]
        center_kv = torch.cat(center, dim=1)
        dist = (center_q.unsqueeze(2) - center_kv.unsqueeze(1)).norm(p=2, dim=-1)
        dist_mask = dist * self.dist_scaler + self.dist_bias

        if attn_masks is None:
            attn_masks = torch.zeros((target.shape[0], target.shape[0]),
                                     dtype=torch.bool, device=target.device)

        # bool mask -> additive float mask, tiled across the key blocks, then
        # offset by the proximity term and expanded to [bs*num_heads, q, k]
        attn_masks = torch.zeros_like(attn_masks, dtype=torch.float).float().masked_fill(
            attn_masks, float("-inf"))
        attn_masks = attn_masks.repeat(1, len(x_proj))
        attn_masks = attn_masks + dist_mask
        attn_masks = attn_masks.unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1)

        outs_dec = self.decoder(
            query=target,
            key=memory,
            value=memory,
            query_pos=query_box_pos_embed,
            key_pos=key_box_pos_embed,
            attn_masks=[attn_masks]
        )

        outs_dec = outs_dec.transpose(1, 2)
        outs = self.task_heads[task_id](outs_dec)

        reference = reference.split(num_queries_per_modality, dim=1)[fused_idx]

        center = (outs['center'] + reference[None, :, :, :2]).sigmoid()
        height = (outs['height'] + reference[None, :, :, 2:3]).sigmoid()
        _center, _height = center.new_zeros(center.shape), height.new_zeros(height.shape)
        _center[..., 0:1] = center[..., 0:1] * (pc_range[3] - pc_range[0]) + pc_range[0]
        _center[..., 1:2] = center[..., 1:2] * (pc_range[4] - pc_range[1]) + pc_range[1]
        _height[..., 0:1] = height[..., 0:1] * (pc_range[5] - pc_range[2]) + pc_range[2]
        outs['center'] = _center
        outs['height'] = _height

        return outs
