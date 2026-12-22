# MEFormer, second stage: trains only PME on top of the finished MoAD run.
# Not trained or evaluated in this repository.
_base_ = ['./moad_voxel0075_vov_1600x640_cbgs.py']

point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
metainfo = dict(classes=class_names)
voxel_size = [0.075, 0.075, 0.2]
dataset_type = 'NuScenesDataset'
data_root = 'data/nuscenes/'
input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

ida_aug_conf = {
    "resize_lim": (0.94, 1.25),
    "final_dim": (640, 1600),
    "bot_pct_lim": (0.0, 0.0),
    "rot_lim": (0.0, 0.0),
    "H": 900,
    "W": 1600,
    "rand_flip": True,
}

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

train_dataloader = dict(
    batch_size=4,
    dataset=dict(dataset=dict(pipeline=train_pipeline)))

model = dict(
    pts_bbox_head=dict(
        use_ensemble=True,
        modalities=dict(
            train=["fused", "bev", "img"],
            test=["fused", "bev", "img"]
        ),
        ensemble=dict(
            type='PMETransformer',
            decoder=dict(
                type="PETRTransformerDecoder",
                return_intermediate=True,
                num_layers=1,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    with_cp=False,
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1),
                    ],
                    ffn_cfgs=dict(
                        type='FFN',
                        embed_dims=256,
                        feedforward_channels=1024,
                        num_fcs=2,
                        ffn_drop=0.,
                        act_cfg=dict(type='ReLU', inplace=True),
                    ),
                    feedforward_channels=1024,
                    operation_order=('cross_attn', 'norm', 'ffn', 'norm')
                ),
            ),
        ),
    ))

# The original LRs assume 8 GPUs. On one GPU, gradient accumulation restores the
# effective batch size. With N GPUs, divide accumulative_counts by N.
optim_wrapper = dict(
    accumulative_counts=8,
    optimizer=dict(lr=1e-4),
)

num_epochs = 6

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=num_epochs,
        eta_min_ratio=1e-3,
        begin=0,
        end=num_epochs,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=int(round(0.4 * num_epochs)),
        eta_min_ratio=0.85 / 0.95,
        begin=0,
        end=int(round(0.4 * num_epochs)),
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=num_epochs - int(round(0.4 * num_epochs)),
        eta_min_ratio=1,
        begin=int(round(0.4 * num_epochs)),
        end=num_epochs,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=1000),
]

custom_hooks = [
    dict(type='FreezeWeightHook', finetune_weight=['pts_bbox_head.ensemble']),
]

train_cfg = dict(max_epochs=num_epochs, val_interval=2)

find_unused_parameters = True

load_from = 'work_dirs/moad_voxel0075_vov_1600x640_cbgs/epoch_20.pth'
resume = False
