# MoAD (MEFormer without PME): LiDAR+camera, voxel 0.10, ResNet-50, 800x320.
_base_ = ['./moad_voxel0075_vov_1600x640_cbgs.py']

point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
metainfo = dict(classes=class_names)
voxel_size = [0.1, 0.1, 0.2]
out_size_factor = 8
dataset_type = 'NuScenesDataset'
data_root = 'data/nuscenes/'
input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

ida_aug_conf = {
    "resize_lim": (0.47, 0.625),
    "final_dim": (320, 800),
    "bot_pct_lim": (0.0, 0.0),
    "rot_lim": (0.0, 0.0),
    "H": 900,
    "W": 1600,
    "rand_flip": True,
}

gt_paste = dict(
    type='UnifiedObjectSample',
    sample_2d=True,
    mixup_rate=0.5,
    db_sampler=dict(
        type='UnifiedDataBaseSampler',
        data_root=data_root,
        info_path=data_root + 'nuscenes_unified_dbinfos_train.pkl',
        img_crop_filter=dict(min_size=20, max_depth=55, max_occlusion=0.8),
        rate=1.0,
        prepare=dict(
            filter_by_difficulty=[-1],
            filter_by_min_points=dict(
                car=5,
                truck=5,
                bus=5,
                trailer=5,
                construction_vehicle=5,
                traffic_cone=5,
                barrier=5,
                motorcycle=5,
                bicycle=5,
                pedestrian=5)),
        classes=class_names,
        sample_groups=dict(
            car=2,
            truck=3,
            construction_vehicle=7,
            bus=4,
            trailer=6,
            barrier=2,
            motorcycle=6,
            bicycle=6,
            pedestrian=2,
            traffic_cone=2),
        points_loader=dict(
            type='LoadPointsFromFile',
            coord_type='LIDAR',
            load_dim=5,
            use_dim=[0, 1, 2, 3, 4],
        )))

train_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4],
    ),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=10,
        use_dim=[0, 1, 2, 3, 4],
    ),
    dict(type='LoadMultiViewImageFromFiles'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    gt_paste,
    dict(
        type='GlobalRotScaleTransAll',
        rot_range=[-0.3925 * 2, 0.3925 * 2],
        scale_ratio_range=[0.9, 1.1],
        translation_std=[0.5, 0.5, 0.5]),
    dict(
        type='CustomRandomFlip3D',
        sync_2d=False,
        flip_ratio_bev_horizontal=0.5,
        flip_ratio_bev_vertical=0.5),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(type='ResizeCropFlipImage', data_aug_conf=ida_aug_conf, training=True),
    dict(type='Pack3DDetInputs', keys=['points', 'img', 'gt_bboxes_3d', 'gt_labels_3d'])
]
train_pipeline_no_gtaug = [t for t in train_pipeline if t is not gt_paste]

test_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4],
    ),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=10,
        use_dim=[0, 1, 2, 3, 4],
    ),
    dict(type='LoadMultiViewImageFromFiles'),
    dict(type='ResizeCropFlipImage', data_aug_conf=ida_aug_conf, training=False),
    dict(type='Pack3DDetInputs', keys=['points', 'img'])
]

train_dataloader = dict(dataset=dict(dataset=dict(pipeline=train_pipeline)))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
val_dataloader = test_dataloader

model = dict(
    img_backbone=dict(
        _delete_=True,
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(2, 3),
        frozen_stages=-1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        with_cp=True,
        style='pytorch'),
    img_neck=dict(in_channels=[1024, 2048]),
    pts_middle_encoder=dict(sparse_shape=[41, 1024, 1024]),
    pts_bbox_head=dict(
        bbox_coder=dict(voxel_size=voxel_size),
        transformer=dict(use_cam_embed=False),
    ),
    train_cfg=dict(
        pts=dict(
            grid_size=[1024, 1024, 40],
            voxel_size=voxel_size)),
    test_cfg=dict(
        pts=dict(
            grid_size=[1024, 1024, 40],
            voxel_size=voxel_size)),
    pts_voxel_layer=dict(voxel_size=voxel_size),
)

# The original LRs assume 8 GPUs. On one GPU, gradient accumulation restores the
# effective batch size. With N GPUs, divide accumulative_counts by N.
optim_wrapper = dict(
    accumulative_counts=4,
    optimizer=dict(lr=1.4e-4),
)

num_epochs = 20
up_epochs = int(round(0.4 * num_epochs))
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=up_epochs,
        eta_min_ratio=3,
        begin=0,
        end=up_epochs,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingLR',
        T_max=num_epochs - up_epochs,
        eta_min_ratio=1e-4,
        begin=up_epochs,
        end=num_epochs,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=up_epochs,
        eta_min_ratio=0.85 / 0.95,
        begin=0,
        end=up_epochs,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=num_epochs - up_epochs,
        eta_min_ratio=1,
        begin=up_epochs,
        end=num_epochs,
        by_epoch=True,
        convert_to_iter_based=True)
]

custom_hooks = [
    dict(
        type='GTPasteFadeHook',
        switch_epoch=num_epochs - 5,
        switch_pipeline=train_pipeline_no_gtaug),
]

load_from = 'work_dirs/pretrained/nuim_r50_imgbackbone-remapped-wrapped.pth'
