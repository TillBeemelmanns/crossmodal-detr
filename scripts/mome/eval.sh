#!/usr/bin/env bash
# Evaluate mome_voxel0075_vov_1600x640_cbgs on nuScenes val.
# Usage: bash scripts/mome/eval.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/mome_refit_from_released_2e/epoch_2.pth}
python tools/test.py projects/MoME/configs/mome_voxel0075_vov_1600x640_cbgs.py "$CKPT" --work-dir work_dirs/eval/mome_voxel0075_vov_1600x640_cbgs
