#!/usr/bin/env bash
# Evaluate mome_camera_drop on nuScenes val.
# Usage: bash scripts/mome/eval_camera_drop.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/mome_refit_from_released_2e/epoch_2.pth}
python tools/test.py projects/MoME/configs/failure_case/mome_camera_drop.py "$CKPT" --work-dir work_dirs/eval/mome_camera_drop
