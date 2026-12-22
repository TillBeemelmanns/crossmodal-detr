# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import Tensor

from mmdet3d.structures import Det3DDataSample

from mmengine.runner import amp
from mmengine.structures import InstanceData
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from mmdet3d.registry import MODELS

from .grid_mask import GridMask
from .spconv_voxelize import SPConvVoxelization
from .fp16_utils import auto_fp16, force_fp32


def _cast_floats_to_fp32(x):
    """Recursively cast floating-point tensors (e.g. AMP bf16/fp16 outputs)
    to fp32; leaves everything else untouched. Autograd flows through the
    casts."""
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, dict):
        return {k: _cast_floats_to_fp32(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cast_floats_to_fp32(v) for v in x)
    return x


@MODELS.register_module()
class CmtDetector(MVXTwoStageDetector):

    def __init__(self,
                 use_grid_mask=False,
                 pts_voxel_encoder=None,
                 pts_voxel_layer=None,
                 pts_middle_encoder=None,
                 pts_fusion_layer=None,
                 img_backbone=None,
                 pts_backbone=None,
                 img_neck=None,
                 pts_neck=None,
                 pts_bbox_head=None,
                 img_roi_head=None,
                 img_rpn_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None,
                 data_preprocessor=None,
                 freeze_modules=(),
                 fp32_head=False,
                 fp32_pts_encoders=False,
                 **kwargs):
        # camera-only configs have no voxel layer
        pts_voxel_cfg = pts_voxel_layer.copy() if pts_voxel_layer else None
        super(CmtDetector, self).__init__(
                pts_voxel_encoder=pts_voxel_encoder,
                pts_middle_encoder=pts_middle_encoder,
                pts_fusion_layer=pts_fusion_layer,
                img_backbone=img_backbone,
                pts_backbone=pts_backbone,
                img_neck=img_neck,
                pts_neck=pts_neck,
                pts_bbox_head=pts_bbox_head,
                img_roi_head=img_roi_head,
                img_rpn_head=img_rpn_head,
                train_cfg=train_cfg,
                test_cfg=test_cfg,
                init_cfg=init_cfg,
                data_preprocessor=data_preprocessor
            )
        
        self.use_grid_mask = use_grid_mask
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.fp32_head = fp32_head
        self.fp32_pts_encoders = fp32_pts_encoders
        if pts_voxel_cfg:
            self.pts_voxel_layer = SPConvVoxelization(**pts_voxel_cfg)

        # Freeze whole sub-modules by attribute name, e.g.
        #   freeze_modules=('pts_middle_encoder', 'pts_backbone', 'pts_neck')
        # This lives in the detector (project code) instead of patching the
        # mmdet3d module classes, and — unlike setting requires_grad only —
        # `train()` below also keeps the frozen modules in eval mode so their
        # BatchNorm running statistics stop updating.
        self._frozen_modules = tuple(freeze_modules)
        for name in self._frozen_modules:
            module = getattr(self, name, None)
            assert module is not None, \
                f'freeze_modules: no sub-module named "{name}"'
            for param in module.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        """Keep frozen sub-modules in eval mode during training (freezes
        BatchNorm running stats and disables dropout in them)."""
        super(CmtDetector, self).train(mode)
        if mode:
            for name in self._frozen_modules:
                getattr(self, name).eval()
        return self

    def init_weights(self):
        """Initialize model weights."""
        super(CmtDetector, self).init_weights()

    @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        if img is None:
            # LiDAR-only configs pack no imgs
            return None
        if isinstance(img, list):
            img = torch.stack(img, dim=0)

        B = img.size(0)
        if img is not None:
            input_shape = img.shape[-2:]
            # update real input shape of each single img
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)
            if img.dim() == 5:
                if img.size(0) == 1 and img.size(1) != 1:
                    img.squeeze_()
                else:
                    B, N, C, H, W = img.size()
                    img = img.view(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        return img_feats_reshaped

    def extract_pts_feat(self, pts, img_feats=None, img_metas=None):
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        if pts is None:
            return None
        voxels, num_points, coors = self.voxelize(pts)
        if self.fp32_pts_encoders and torch.is_autocast_enabled():
            with torch.autocast(device_type='cuda', enabled=False):
                voxel_features = self.pts_voxel_encoder(
                    voxels.float(), num_points, coors)
                batch_size = coors[-1, 0] + 1
                x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        else:
            voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
            batch_size = coors[-1, 0] + 1
            x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x
    
    def extract_feat(self, points=None, img=None, img_metas=None):
        """Extract features from images and points."""
        img_feats = self.extract_img_feat(img=img, img_metas=img_metas)
        pts_feats = self.extract_pts_feat(pts=points, img_feats=img_feats, img_metas=img_metas)
        return pts_feats, img_feats

    @torch.no_grad()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        return voxels, num_points, coors_batch

    @force_fp32(apply_to=('pts_feats', 'img_feats'))
    def forward_pts_train(self,
                          pts_feats,
                          img_feats,
                          batch_img_metas,
                          batch_gt_instances_3d,
                          gt_bboxes_ignore=None):
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            img_feats (list[torch.Tensor]): Features of image branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            batch_img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.

        Returns:
            dict: Losses of each branch.
        """
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]

        if self.fp32_head and torch.is_autocast_enabled():
            # head forward AND losses in fp32 (see __init__ for rationale);
            # the backbone/neck features arrive as bf16 and are cast up here
            pts_feats = _cast_floats_to_fp32(pts_feats)
            img_feats = _cast_floats_to_fp32(img_feats)
            with torch.autocast(device_type='cuda', enabled=False):
                outs = self.pts_bbox_head(
                    pts_feats, img_feats, batch_img_metas,
                    batch_gt_instances_3d)
                losses = self.pts_bbox_head.loss_by_feat(
                    batch_gt_instances_3d, outs)
            return losses

        outs = self.pts_bbox_head(pts_feats, img_feats, batch_img_metas, batch_gt_instances_3d)

        if torch.is_autocast_enabled():
            # Compute losses in fp32 even when the forward runs under AMP
            # autocast: mmcv's sigmoid_focal_loss CUDA kernel has no bf16
            # support, and loss computation is precision-critical anyway.
            # This mirrors the original CMT CustomFp16OptimizerHook, which
            # excluded the head (incl. losses) from fp16.
            outs = _cast_floats_to_fp32(outs)
            with torch.autocast(device_type='cuda', enabled=False):
                losses = self.pts_bbox_head.loss_by_feat(
                    batch_gt_instances_3d, outs)
        else:
            losses = self.pts_bbox_head.loss_by_feat(
                batch_gt_instances_3d, outs)
        return losses

    def loss(self, batch_inputs_dict: Dict[List, Tensor],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        """Forward training function.

        Args:
            inputs (dict): Input dict containing 'points' and 'imgs'
            data_samples (list): List of data samples with ground truth
        Returns:
            dict: Losses of different branches.
        """
        # .get: camera-only configs pack no points, LiDAR-only no imgs
        points = batch_inputs_dict.get('points')
        img = batch_inputs_dict.get('imgs')

        batch_img_metas = [ds.metainfo for ds in batch_data_samples]
        batch_gt_instances_3d = [ds.gt_instances_3d for ds in batch_data_samples]

        if img is not None:
            batch_img_metas = self.add_lidar2img(img, batch_img_metas)

        pts_feats, img_feats = self.extract_feat(points=points, img=img, img_metas=batch_img_metas)

        losses = dict()
        if pts_feats is not None or img_feats is not None:
            losses_pts = self.forward_pts_train(pts_feats, img_feats, batch_img_metas, batch_gt_instances_3d)
            losses.update(losses_pts)
        return losses

    def simple_test_pts(self, x, x_img, batch_img_metas, rescale=False):
        """Test function of point cloud branch."""
        outs = self.pts_bbox_head(x, x_img, batch_img_metas)
        bbox_results = self.pts_bbox_head.get_bboxes(outs, batch_img_metas, rescale=rescale)
        return bbox_results

    def simple_test(self, batch_img_metas, points=None, img=None, rescale=False):
        """Test function without augmentation."""
        if img is not None:
            batch_img_metas = self.add_lidar2img(img, batch_img_metas)
        
        pts_feats, img_feats = self.extract_feat(points=points, img=img, img_metas=batch_img_metas)
        
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
        
        bbox_pts = self.simple_test_pts(pts_feats, img_feats, batch_img_metas, rescale)
        
        bbox_list = [dict() for i in range(len(batch_img_metas))]
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        return bbox_list

    def predict(self, batch_inputs_dict, batch_data_samples, mode=None, **kwargs):
        """Predict method for inference."""
        points = batch_inputs_dict.get('points')
        img = batch_inputs_dict.get('imgs')

        batch_img_metas = [ds.metainfo for ds in batch_data_samples]

        results_list_3d = self.simple_test(batch_img_metas, points, img, **kwargs)

        for i, data_sample in enumerate(batch_data_samples):
            results_list_3d_i = InstanceData(
                metainfo=results_list_3d[i]['pts_bbox'])
            data_sample.pred_instances_3d = results_list_3d_i
            data_sample.pred_instances = InstanceData()

        return batch_data_samples

    def add_lidar2img(self, img, batch_input_metas):
        """add 'lidar2img' transformation matrix into batch_input_metas.

        Args:
            batch_input_metas (list[dict]): Meta information of multiple inputs
                in a batch.
        Returns:
            batch_input_metas (list[dict]): Meta info with lidar2img added
        """
        for meta in batch_input_metas:
            lidar2img_rts = []
            # obtain lidar to image transformation matrix
            for i in range(len(meta['cam2img'])):
                lidar2cam_rt = torch.tensor(meta['lidar2cam'][i]).double()
                intrinsic = torch.tensor(meta['cam2img'][i]).double()
                viewpad = torch.eye(4).double()
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt)
                lidar2img_rts.append(lidar2img_rt)
            meta['lidar2img'] = lidar2img_rts
            img_shape = meta['img_shape'][:3]
            meta['img_shape'] = [img_shape] * len(img[0])

        return batch_input_metas
