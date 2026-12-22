#!/usr/bin/env bash
# Evaluate mome_lidar_drop on nuScenes val.
# Usage: bash scripts/mome/eval_lidar_drop.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/mome_refit_from_released_2e/epoch_2.pth}
python tools/test.py projects/MoME/configs/failure_case/mome_lidar_drop.py "$CKPT" --work-dir work_dirs/eval/mome_lidar_drop
