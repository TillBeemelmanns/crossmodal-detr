#!/usr/bin/env bash
# Create the nuScenes info files and, for training the LiDAR/fusion models, the
# multimodal GT database (LiDAR points + one image crop per object, ~49 GB).
set -e
cd "$(dirname "$0")/.."
python /opt/mmdetection3d/tools/create_data.py nuscenes \
    --root-path data/nuscenes --out-dir data/nuscenes --extra-tag nuscenes
python projects/CMT/tools/create_unified_gt_database.py \
    --data-root data/nuscenes/ \
    --crop-dir data/nuscenes/nuscenes_gt_database_img \
    --out-dir data/nuscenes \
    --workers 16
