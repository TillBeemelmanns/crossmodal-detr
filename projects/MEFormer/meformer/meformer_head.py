# ------------------------------------------------------------------------
# Copyright (c) 2023 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# Copyright (c) 2024 Juhan Cha, Minseok Joo et al. All Rights Reserved.
# Ported from https://github.com/hanchaa/MEFormer (mmdet3d 0.x) to
# mmdet3d 1.x, on top of the CMT port in projects/CMT/.
# ------------------------------------------------------------------------
import copy

import torch
from mmdet.models.layers.transformer import inverse_sigmoid

from mmdet3d.registry import MODELS

from projects.CMT.cmt.cmt_head import CmtHead, pos2embed


@MODELS.register_module()
class MEFormerHead(CmtHead):
    """MEFormer detection head = CMT's head with modality-agnostic decoding.

    Upstream MEFormer forked CMT's head wholesale; here it is a subclass,
    because everything that produces a *number* is byte-identical to CMT:
    ``prepare_for_dn``, ``_rv_pe``, ``_bev_query_embed``, ``_rv_query_embed``,
    ``query_embed``, target assignment, all loss functions, ``get_bboxes``.
    Only three things genuinely change, and they are the three methods
    overridden below:

    1. ``__init__`` — optionally builds the PME ``ensemble`` module. CMT's
       ``loss_heatmap`` is built but never used by either model (kept in the
       parent, harmless, no parameters).
    2. ``forward`` — asks the MoAD transformer for one decoder output *per
       modality*, concatenates them along the query axis so a single task-head
       call covers all of them, then splits the predictions back apart.
    3. ``loss_by_feat`` — runs the parent's loss once per modality and
       suffixes the keys, giving ``loss_cls_fused`` / ``loss_cls_bev`` /
       ``loss_cls_img`` exactly as upstream names them.

    Upstream's ``rv_box_mask`` branch in ``MultiTaskBBoxCoder`` is dead code
    (nothing ever writes that key), which is why this port reuses CMT's coder
    unchanged.
    """

    def __init__(self,
                 *args,
                 use_ensemble=False,
                 ensemble=None,
                 modalities=dict(train=['fused', 'bev', 'img'], test=['fused']),
                 pc_range=None,
                 common_heads=dict(
                     center=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)
                 ),
                 separate_head=dict(
                     type='SeparateTaskHead', init_bias=-2.19, final_kernel=1),
                 **kwargs):
        # CmtHead.__init__ mutates `separate_head` in place (it .update()s the
        # per-task fields onto it); deepcopy so the ensemble below builds from
        # the config as written.
        ensemble_separate_head = copy.deepcopy(separate_head)
        ensemble_common_heads = copy.deepcopy(common_heads)

        super(MEFormerHead, self).__init__(
            *args,
            common_heads=common_heads,
            separate_head=separate_head,
            **kwargs)

        # CmtHead derives pc_range from the bbox_coder; MEFormer configs also
        # pass it explicitly. Accept it, but refuse a silent mismatch.
        if pc_range is not None:
            assert list(pc_range) == list(self.pc_range), (
                f'pc_range={list(pc_range)} disagrees with '
                f'bbox_coder.pc_range={list(self.pc_range)}')

        self.modalities = modalities
        self.use_ensemble = use_ensemble

        if self.use_ensemble:
            ensemble = copy.deepcopy(ensemble)
            ensemble['heads'] = ensemble_common_heads
            ensemble['separate_head'] = ensemble_separate_head
            ensemble['num_classes'] = self.num_classes
            self.ensemble = MODELS.build(ensemble)
        else:
            self.ensemble = None

    def forward(self, x_pts, x_img, batch_input_metas, batch_gt_instances_3d=None, **kwargs):
        """
            x_pts: list of [bs, c, h, w]; x_img: list of [bs, v, c, h, w]
            return list over tasks of dict(head_name -> ...). During training
            each value is a LIST over modalities of
            [num_dec, bs, num_query, dim]; at test time it is a single tensor.
        """
        x = x_pts[0]
        x = self.shared_conv(x)

        reference_points = self.reference_points.weight
        reference_points, attn_mask, mask_dict = self.prepare_for_dn(
            x.shape[0], reference_points, batch_gt_instances_3d)

        x_img = x_img[0]
        rv_pos_embeds = self._rv_pe(x_img, batch_input_metas)
        bev_pos_embeds = self.bev_embedding(
            pos2embed(self.coords_bev.to(x.device), num_pos_feats=self.hidden_dim))

        bev_query_embeds, rv_query_embeds = self.query_embed(
            reference_points, batch_input_metas)

        modalities = list(self.modalities['train' if self.training else 'test'])
        outs_dec = self.transformer(
            x, x_img, bev_query_embeds, rv_query_embeds,
            bev_pos_embeds, rv_pos_embeds, batch_input_metas,
            attn_masks=attn_mask, modalities=modalities
        )
        # one task-head call for all modalities: concatenate along the query
        # axis, remember the block sizes so they can be split apart again
        num_queries_per_modality = [m.shape[2] for m in outs_dec]
        outs_dec = torch.cat(outs_dec, dim=2)
        outs_dec = torch.nan_to_num(outs_dec)

        reference = inverse_sigmoid(reference_points.clone())
        reference = reference.repeat(1, len(modalities), 1)

        return self._decode_tasks_moad(
            outs_dec, reference, mask_dict, modalities, num_queries_per_modality,
            attn_mask)

    def _decode_tasks_moad(self, outs_dec, reference, mask_dict, modalities,
                           num_queries_per_modality, attn_mask):
        """Per-task decoding; the MoAD/PME counterpart of ``_decode_tasks``."""
        ret_dicts = []
        flag = 0
        for task_id, task in enumerate(self.task_heads, 0):
            outs = task(outs_dec)
            center = (outs['center'] + reference[None, :, :, :2]).sigmoid()
            height = (outs['height'] + reference[None, :, :, 2:3]).sigmoid()
            _center, _height = center.new_zeros(center.shape), height.new_zeros(height.shape)
            _center[..., 0:1] = center[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0]
            _center[..., 1:2] = center[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1]
            _height[..., 0:1] = height[..., 0:1] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2]
            outs['center'] = _center
            outs['height'] = _height

            # per-task locals: upstream reassigns the shared `modalities` /
            # `num_queries_per_modality` inside this loop, so with >1 task the
            # ensemble would only run for task 0. nuScenes CMT/MEFormer use a
            # single task so it never fires there, but keep it correct.
            task_modalities = modalities
            task_num_queries = num_queries_per_modality

            if self.use_ensemble and 'fused' in task_modalities:
                pc_range = torch.as_tensor(
                    self.pc_range, dtype=torch.float32, device=reference.device)
                outs = self.ensemble(
                    outs_dec,
                    reference,
                    outs,
                    task_modalities,
                    task_num_queries,
                    task_id,
                    pc_range,
                    attn_mask
                )
                task_modalities = ['ensemble']
                task_num_queries = [outs['center'].shape[2]]

            if self.training:
                for key in list(outs.keys()):
                    outs[key] = list(outs[key].split(task_num_queries, dim=2))

            outs['modalities'] = task_modalities

            if mask_dict and mask_dict['pad_size'] > 0:
                # shallow copy: only the two label entries are re-bound below
                # (a deepcopy of the CUDA tensors costs a device sync)
                task_mask_dict = mask_dict.copy()
                class_name = self.class_names[task_id]

                known_lbs_bboxes_label = task_mask_dict['known_lbs_bboxes'][0]
                known_labels_raw = task_mask_dict['known_labels_raw']
                new_lbs_bboxes_label = known_lbs_bboxes_label.new_zeros(known_lbs_bboxes_label.shape)
                new_lbs_bboxes_label[:] = len(class_name)
                new_labels_raw = known_labels_raw.new_zeros(known_labels_raw.shape)
                new_labels_raw[:] = len(class_name)
                task_masks = [
                    torch.where(known_lbs_bboxes_label == class_name.index(i) + flag)
                    for i in class_name
                ]
                task_masks_raw = [
                    torch.where(known_labels_raw == class_name.index(i) + flag)
                    for i in class_name
                ]
                for cname, task_mask, task_mask_raw in zip(class_name, task_masks, task_masks_raw):
                    new_lbs_bboxes_label[task_mask] = class_name.index(cname)
                    new_labels_raw[task_mask_raw] = class_name.index(cname)
                task_mask_dict['known_lbs_bboxes'] = (
                    new_lbs_bboxes_label, task_mask_dict['known_lbs_bboxes'][1])
                task_mask_dict['known_labels_raw'] = new_labels_raw
                flag += len(class_name)

                for key in list(outs.keys()):
                    if key == 'modalities':
                        continue
                    outs['dn_' + key] = []
                    for i in range(len(outs[key])):
                        outs['dn_' + key].append(outs[key][i][:, :, :mask_dict['pad_size'], :])
                        outs[key][i] = outs[key][i][:, :, mask_dict['pad_size']:, :]
                outs['dn_mask_dict'] = task_mask_dict

            ret_dicts.append(outs)

        return ret_dicts

    def loss_by_feat(self, batch_gt_instances_3d, preds_dicts, **kwargs):
        """Supervise every decoded modality, with the parent's loss.

        ``forward`` left each entry as a list over modalities; peel off one
        modality at a time and hand CMT's ``loss_by_feat`` the plain-tensor
        dicts it expects. Key naming matches upstream: ``loss_cls_fused``,
        ``d0.loss_bbox_bev``, ``dn_loss_cls_img``, ...
        """
        modalities = preds_dicts[0]['modalities']

        loss_dict = dict()
        for i, modality in enumerate(modalities):
            single_modality_preds = []
            for preds_dict in preds_dicts:
                single = dict()
                for key, value in preds_dict.items():
                    if key == 'modalities':
                        continue
                    if key == 'dn_mask_dict':
                        single[key] = value
                    else:
                        single[key] = value[i]
                single_modality_preds.append(single)

            for key, value in super(MEFormerHead, self).loss_by_feat(
                    batch_gt_instances_3d, single_modality_preds, **kwargs).items():
                loss_dict[f'{key}_{modality}'] = value

        return loss_dict
