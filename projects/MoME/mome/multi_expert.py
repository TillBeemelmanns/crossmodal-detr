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
# Copyright (c) 2025 Konyul Park, Yecheol Kim et al. All Rights Reserved.
# Ported from https://github.com/konyul/MoME (mmdet3d 0.x, CVPR 2025) to
# mmdet3d 1.x, on top of the MEFormer and CMT ports in this repository.
# ------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from mmdet3d.registry import MODELS

from projects.MEFormer.meformer.moad_transformer import MOADTransformer


@MODELS.register_module()
class MultiExpert(MOADTransformer):
    """Multi-Expert Decoding with an Adaptive Query Router (AQR).

    MoAD runs *every* query through all three experts and supervises each.
    MoME instead routes **each query to exactly one expert**, which is what
    makes it cheap and what makes it degrade gracefully when a sensor fails.

    Two parts:

    **AQR + LAM** (:meth:`route_queries`). Each query's reference point is
    projected into the images (taking the first camera whose FoV contains it)
    and onto the BEV grid. A *locality-aware mask* then restricts a single
    cross-attention layer to a window around those two projections —
    ``window_sizes=[15, 5]`` means a 15x15 patch of the 40x100 per-view image
    grid and a 5x5 patch of the 180x180 BEV grid. Reading only the tokens near
    where the query actually lands is what lets one layer judge whether the
    camera evidence, the LiDAR evidence, or both are trustworthy *there*.
    ``selected_cls`` turns that into 3 logits per query, supervised by
    cross-entropy against the ``modalmask`` one-hot that
    :class:`~projects.MoME.mome.transform_3d.MoMEModalMask3D` writes.

    **Routed decoding** (:meth:`forward`). For expert ``i``, gather the queries
    with ``argmax == i``, run the shared decoder on just those, and scatter the
    results back into a zero tensor. The head then recovers them by picking the
    non-zero rows (see ``zero_idx``).

    Layout note: ``CmtDetector`` (1.x) hands the head ``[B, N, C, H, W]`` where
    the 0.x code passed ``[B*N, C, H, W]``; the rearranges below account for
    that. Upstream hard-codes the vov geometry (40x100 image grid, 6 views,
    180x180 BEV, pc_range 54); here those are derived from the tensors so a
    different config fails loudly instead of silently mis-indexing.
    """

    def __init__(self,
                 use_type_embed=True,
                 use_cam_embed=False,
                 window_sizes=[15, 5],
                 encoder=None,
                 decoder=None,
                 init_cfg=None):
        super(MultiExpert, self).__init__(
            use_type_embed=use_type_embed,
            use_cam_embed=use_cam_embed,
            encoder=encoder,
            decoder=decoder,
            init_cfg=init_cfg)
        assert self.encoder is not None, \
            'MultiExpert needs an `encoder` config: it is the AQR layer'
        self.e_num_heads = self.encoder.layers[0].attentions[0].num_heads
        self.selected_cls = nn.Linear(self.embed_dims, 3)
        self.window_sizes = window_sizes
        # NOTE: deliberately a function, not an `nn.CrossEntropyLoss` module.
        # That class carries a `weight` attribute (the optional per-class
        # weights) which defaults to None, and registering it here would make
        # it a submodule -- so MOADTransformer.init_weights' `hasattr(m,
        # 'weight')` xavier sweep would hit `None.dim()` and crash the whole
        # run at startup. Upstream only dodges this because it assigns
        # `self._criterion` inside the forward pass, after init_weights.

    @staticmethod
    def _window_mask(flat_idx, grid_h, grid_w, n_blocks, window_size):
        """Boolean attention mask keeping only a ``window_size`` square around
        each query's projected cell.

        ``flat_idx`` is ``block * grid_h * grid_w + row * grid_w + col``.
        True = masked out, matching mmcv's attention convention. Row/column
        distances are checked explicitly so a window never wraps onto the
        next row or bleeds into the neighbouring camera view.
        """
        total = n_blocks * grid_h * grid_w
        bs, num_queries = flat_idx.shape
        dev = flat_idx.device

        offsets = torch.arange(-(window_size // 2), window_size // 2 + 1, device=dev)
        window_offsets = (offsets.unsqueeze(1) * grid_w + offsets.unsqueeze(0)).reshape(-1)
        indices = flat_idx.unsqueeze(-1) + window_offsets.unsqueeze(0).unsqueeze(0)

        query_rows = (flat_idx % (grid_h * grid_w)) // grid_w
        query_cols = flat_idx % grid_w
        index_rows = (indices % (grid_h * grid_w)) // grid_w
        index_cols = indices % grid_w
        valid = ((index_rows - query_rows.unsqueeze(-1)).abs() <= window_size // 2) \
            & ((index_cols - query_cols.unsqueeze(-1)).abs() <= window_size // 2) \
            & (indices >= 0) & (indices < total)

        indices = torch.clamp(indices, 0, total - 1).long()
        mask = torch.ones(bs, num_queries, total, dtype=torch.bool, device=dev)
        b_idx = torch.arange(bs, device=dev).view(-1, 1, 1).expand_as(indices)
        q_idx = torch.arange(num_queries, device=dev).view(1, -1, 1).expand_as(indices)
        mask[b_idx[valid], q_idx[valid], indices[valid]] = False
        return mask

    def route_queries(self, memory, memory_v, query_embed, pos_embed,
                      ref_points, pc_range, x_img, img_metas, reg_branch=None):
        """AQR: 3 logits per query saying which expert should decode it."""
        bs, num_views = x_img.shape[0], x_img.shape[1]
        feat_h, feat_w = x_img.shape[-2:]

        # reference points (normalised) -> metric LiDAR coordinates
        _ref = ref_points.float().new_zeros(ref_points.shape)
        for i in range(3):
            _ref[..., i:i + 1] = ref_points[..., i:i + 1].float() * \
                (pc_range[3 + i] - pc_range[i]) + pc_range[i]
        _, num_queries, _ = _ref.shape

        # ---- project into every camera, keep the first view that contains it
        # fp32 throughout: the flat token indices below run to num_views *
        # feat_h * feat_w (24000 for the vov config) and fp16 cannot represent
        # integers above 2048 exactly, so doing this under autocast would
        # silently route queries to the wrong feature cells.
        lidar2img = np.stack([np.stack(m['lidar2img']) for m in img_metas])
        lidar2img = torch.as_tensor(lidar2img, dtype=torch.float32, device=_ref.device)
        pos_4d = torch.cat([_ref, _ref.new_ones(bs, num_queries, 1)], dim=-1).float()
        with torch.autocast(device_type=pos_4d.device.type, enabled=False):
            pts_2d = torch.einsum('bni,bvij->bvnj', pos_4d, lidar2img.transpose(2, 3))
        pts_2d[..., 2] = torch.clip(pts_2d[..., 2], min=1e-5, max=99999)
        pts_2d[..., 0] /= pts_2d[..., 2]
        pts_2d[..., 1] /= pts_2d[..., 2]

        # Upstream reads img_metas[0]['img_shape'][0][:2]. Do NOT do that here:
        # CmtDetector.add_lidar2img rewrites `img_shape` as
        # `[meta['img_shape'][:3]] * num_views`, which is meant for a single
        # (H, W, C) tuple but silently nests when the pipeline already supplies
        # one shape per view (ResizeCropFlipImage does) -- `img_shape[0]` then
        # holds three shape tuples, not H/W/C. Nothing else in CMT/MEFormer
        # ever reads the key, so the mangling went unnoticed; MoME's router is
        # its first consumer.
        # `pad_shape` is the (H, W) the data preprocessor actually produced and
        # is what CmtHead._rv_pe already uses for this same feature-grid <->
        # image-coordinate mapping. Identical to upstream here (640x1600 and
        # 320x800 are both divisible by pad_size_divisor=32, so pad == crop),
        # and strictly more correct when padding is non-trivial.
        img_h, img_w = img_metas[0]['pad_shape'][:2]
        fov = ((pts_2d[..., 0] < img_w) & (pts_2d[..., 0] >= 0)
               & (pts_2d[..., 1] < img_h) & (pts_2d[..., 1] >= 0))
        # prepend a False row so argmax returns 0 for "in no view at all"
        fov = torch.cat([fov.new_zeros(bs, 1, num_queries), fov], dim=1)
        first_view = fov.to(torch.float32).argmax(dim=1)
        first_view[first_view == 0] = -1
        first_view[first_view != -1] -= 1

        b_idx = torch.arange(bs, device=_ref.device).unsqueeze(1).expand(-1, num_queries)
        q_idx = torch.arange(num_queries, device=_ref.device).unsqueeze(0).expand(bs, -1)
        seen = first_view != -1
        pts_pers = torch.full((bs, num_queries, 2), float('nan'), device=_ref.device)
        pts_pers[b_idx[seen], q_idx[seen]] = \
            pts_2d[b_idx[seen], first_view[seen], q_idx[seen]][..., [1, 0]]  # -> (H, W)
        pts_pers = torch.cat([first_view.unsqueeze(-1), pts_pers], dim=-1)
        pts_pers[..., 1:] = torch.floor(pts_pers[..., 1:] * (feat_h / img_h))
        pts_pers[pts_pers[..., 0] == -1] = 0.0

        # ---- project onto the BEV grid
        bev_h = bev_w = self._bev_size
        pts_bev = torch.floor(
            (_ref[..., :2] - _ref.new_tensor(pc_range[:2]))
            * (self._bev_size / (pc_range[3] - pc_range[0]))
        )[..., [1, 0]]  # feature dim is (x, y) -> index as (y, x)
        pts_bev = pts_bev.clamp(0, self._bev_size - 1)
        bev_flat = pts_bev[..., 0] * bev_w + pts_bev[..., 1]

        img_flat = (pts_pers[..., 0] * feat_h * feat_w
                    + pts_pers[..., 1] * feat_w + pts_pers[..., 2])

        img_mask = self._window_mask(img_flat, feat_h, feat_w, num_views,
                                     self.window_sizes[0])
        bev_mask = self._window_mask(bev_flat, bev_h, bev_w, 1,
                                     self.window_sizes[1])
        # memory order is [BEV tokens, RV tokens] -- must match forward()
        fusion_mask = torch.cat([bev_mask, img_mask], dim=-1)
        fusion_mask = fusion_mask.unsqueeze(1).repeat(
            1, self.e_num_heads, 1, 1).flatten(0, 1)

        target = torch.zeros_like(query_embed)
        target = self.encoder(
            query=target,
            key=memory,
            value=memory_v,
            query_pos=query_embed,
            key_pos=pos_embed,
            attn_masks=[fusion_mask],
            reg_branch=reg_branch,
        )
        target = target.squeeze(0).transpose(1, 0) if target.shape[0] == 0 \
            else target[-1].transpose(1, 0)
        logits = self.selected_cls(target)

        if self.training:
            assert all('modalmask' in m for m in img_metas), (
                "MoME's router is supervised by `modalmask`; add "
                "MoMEModalMask3D to the pipeline and 'modalmask' to "
                "Pack3DDetInputs(meta_keys=...)")
            tgt = torch.as_tensor([m['modalmask'] for m in img_metas],
                                  device=logits.device, dtype=torch.float32)
            tgt = tgt.unsqueeze(1).repeat(1, logits.shape[1], 1)
            # soft-target cross-entropy: `modalmask` is one-hot, so this is
            # ordinary CE, but keeping the float form matches upstream exactly
            router_loss = F.cross_entropy(logits.reshape(-1, 3), tgt.reshape(-1, 3))
        else:
            router_loss = None
        return logits, router_loss

    def forward(self, x, x_img, bev_query_embed, rv_query_embed, bev_pos_embed,
                rv_pos_embed, img_metas, attn_masks=None, modalities=None,
                reg_branch=None, ref_points=None, pc_range=None):
        """
        Returns:
            tuple: ``(out_decs, ca_dict)`` where ``out_decs`` is one
            ``[num_layers, bs, num_query, c]`` per modality with **zeros in
            the slots this expert was not routed**, and ``ca_dict['zero_idx']``
            marks the slots that were.
        """
        bs, c, h, w = x.shape
        self._bev_size = h
        assert h == w, f'expected a square BEV grid, got {h}x{w}'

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

        # ---- AQR runs once, on the fused memory
        fused_memory = torch.cat([bev_memory, rv_memory], dim=0)
        fused_pos = torch.cat([bev_pos_embed, rv_pos_embed], dim=0)
        fused_query = (bev_query_embed + rv_query_embed).transpose(0, 1)
        qmod_logits, router_loss = self.route_queries(
            fused_memory, fused_memory, fused_query, fused_pos,
            ref_points, pc_range, x_img, img_metas, reg_branch=reg_branch)
        q_sel = qmod_logits.max(-1)[1]

        out_decs = []
        ca_dict = {'zero_idx': [], 'qmod_sel_loss': router_loss,
                   'qmod_logits': qmod_logits}

        for idx, modality in enumerate(modalities):
            if modality == "fused":
                memory, pos_embed = fused_memory, fused_pos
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

            query_embed = query_embed.transpose(0, 1)
            target = torch.zeros_like(query_embed)
            target_o = torch.zeros(
                (self.decoder.num_layers, *target.shape), device=target.device,
                dtype=target.dtype)

            # decode only the queries routed to this expert, one sample at a
            # time (each sample routes a different subset, so they cannot be
            # batched without padding)
            for b in range(bs):
                sel = (q_sel[b] == idx)
                if sel.sum() == 0:
                    continue
                out_dec = self.decoder(
                    query=target[:, b][sel].unsqueeze(1),
                    key=memory[:, b].unsqueeze(1),
                    value=memory_v[:, b].unsqueeze(1),
                    query_pos=query_embed[:, b][sel].unsqueeze(1),
                    key_pos=pos_embed[:, b].unsqueeze(1),
                    attn_masks=[attn_masks[sel][:, sel] if attn_masks is not None else None,
                                None],
                    reg_branch=reg_branch,
                )
                target_o[:, :, b][:, sel] = out_dec[:, :, 0]

            ca_dict['zero_idx'].append((target_o.sum(-1) != 0).transpose(1, 2).clone())
            out_decs.append(target_o.transpose(1, 2))

        return out_decs, ca_dict
