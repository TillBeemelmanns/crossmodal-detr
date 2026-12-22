#!/usr/bin/env bash
# Evaluate cmt_lidar_voxel0075_cbgs on nuScenes val.
# Usage: bash scripts/cmt/eval_lidar.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/cmt_lidar_voxel0075_cbgs/epoch_20.pth}
python tools/test.py projects/CMT/configs/cmt_lidar_voxel0075_cbgs.py "$CKPT" --work-dir work_dirs/eval/cmt_lidar_voxel0075_cbgs
