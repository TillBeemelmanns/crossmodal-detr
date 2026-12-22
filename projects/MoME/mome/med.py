# ------------------------------------------------------------------------
# Copyright (c) 2023 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# Copyright (c) 2025 Konyul Park, Yecheol Kim et al. All Rights Reserved.
# Ported from https://github.com/konyul/MoME (mmdet3d 0.x, CVPR 2025) to
# mmdet3d 1.x, on top of the MEFormer and CMT ports in this repository.
# ------------------------------------------------------------------------
import torch
from mmdet.models.layers.transformer import inverse_sigmoid

from mmdet3d.registry import MODELS

from projects.CMT.cmt.cmt_head import pos2embed
from projects.MEFormer.meformer.meformer_head import MEFormerHead


@MODELS.register_module()
class MultiExpertDecoding(MEFormerHead):
    """MoME's head: MEFormer's head with routed decoding instead of PME.

    Upstream forked MEFormer's head; here it is a subclass, because only two
    things change:

    1. :meth:`forward` — the transformer now also returns ``ca_dict``. At test
       time each query was decoded by exactly one expert, so its outputs sit
       in one of the three concatenated blocks and the other two are zero;
       ``zero_idx`` marks the live slots and they are gathered back into a
       single set of ``num_query`` predictions.
    2. :meth:`loss_by_feat` — adds the router's cross-entropy term.

    Everything else — DN preparation, positional embeddings, assignment, the
    per-modality losses, ``get_bboxes`` — is inherited unchanged from
    :class:`MEFormerHead` / :class:`CmtHead`.

    **Batch size 1 at test time.** The gather is written against a single
    sample (upstream indexes ``[-1]`` into the batch); with more than one
    sample per GPU the queries of different samples select different numbers
    of slots and cannot be stacked. ``forward`` asserts this rather than
    silently producing garbage.

    Two upstream code paths are deliberately not ported because nothing can
    reach them: a ``visualize_queries`` debug closure that is defined but
    never called, and a ``cfa_mq_idx`` branch in the DN loss that reads
    ``self.ensemble`` — an attribute this head does not have, so it would
    raise if it ever fired.
    """

    def __init__(self, *args, use_ensemble=False, **kwargs):
        assert not use_ensemble, \
            'MoME routes queries to single experts; it has no PME ensemble'
        super(MultiExpertDecoding, self).__init__(
            *args, use_ensemble=False, **kwargs)

    def forward(self, x_pts, x_img, batch_input_metas, batch_gt_instances_3d=None, **kwargs):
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
        outs_dec, ca_dict = self.transformer(
            x, x_img, bev_query_embeds, rv_query_embeds,
            bev_pos_embeds, rv_pos_embeds, batch_input_metas,
            attn_masks=attn_mask, modalities=modalities,
            ref_points=reference_points, pc_range=self.pc_range,
        )
        num_queries_per_modality = [m.shape[2] for m in outs_dec]
        outs_dec = torch.cat(outs_dec, dim=2)

        reference = inverse_sigmoid(reference_points.clone())
        reference = reference.repeat(1, len(modalities), 1)

        if not self.training:
            # Gather the routed queries: of the 3 x num_query concatenated
            # slots, exactly the ones this query's expert wrote are non-zero.
            assert x.shape[0] == 1, (
                f'MoME inference requires batch_size=1 per GPU (got '
                f'{x.shape[0]}): the routed-query gather below is per-sample '
                'and different samples keep different numbers of slots.')
            num_decoder = outs_dec.shape[0]
            zero_idx = torch.cat(ca_dict['zero_idx'], dim=2)   # [dec, bs, 3*nq]
            live = zero_idx[-1][-1]                            # last layer, the sample
            outs_dec = outs_dec[-1][-1][live]                  # [K, dim]
            outs_dec = outs_dec.unsqueeze(0).repeat(num_decoder, 1, 1).unsqueeze(1)
            reference = reference[zero_idx[-1]][None, ...]
            num_queries_per_modality = [outs_dec.shape[2]]
            modalities = ['routed']

        outs_dec = torch.nan_to_num(outs_dec)

        ret_dicts = self._decode_tasks_moad(
            outs_dec, reference, mask_dict, modalities,
            num_queries_per_modality, attn_mask)

        if ca_dict.get('qmod_sel_loss') is not None:
            # one router per forward, not per task -> attach to the first task
            ret_dicts[0]['qmod_sel_loss'] = ca_dict['qmod_sel_loss']
        return ret_dicts

    def loss_by_feat(self, batch_gt_instances_3d, preds_dicts, **kwargs):
        router_loss = preds_dicts[0].pop('qmod_sel_loss', None)
        loss_dict = super(MultiExpertDecoding, self).loss_by_feat(
            batch_gt_instances_3d, preds_dicts, **kwargs)
        if router_loss is not None:
            loss_dict['qmod_sel_loss'] = router_loss
        return loss_dict
