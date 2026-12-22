# Ablation: the r50 fusion config with UnifiedObjectSampleV2 compositing.
# The pipeline is written out in full: keep it in sync with the parent.
_base_ = ['./cmt_fusion_voxel0100_r50_800x320_cbgs.py']

point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
data_root = 'data/nuscenes/'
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
    type='UnifiedObjectSampleV2',
    sample_2d=True,
    mixup_rate=0.5,
    feather_px=3,
    max_occluded_frac=0.6,
    min_paste_px=8,
    preserve_aspect=True,
    restore_raw_full=True,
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
    dict(type='ModalMask3D', mode='train'),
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

train_dataloader = dict(dataset=dict(dataset=dict(pipeline=train_pipeline)))

# Drop GT-paste for the last 5 epochs. mmdet's PipelineSwitchHook does not work
# through CBGSDataset, see cmt/hooks.py.
custom_hooks = [
    dict(
        type='GTPasteFadeHook',
        switch_epoch=15,
        switch_pipeline=train_pipeline_no_gtaug),
]
