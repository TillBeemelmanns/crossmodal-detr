#!/usr/bin/env bash
# Evaluate moad_voxel0075_vov_1600x640_cbgs on nuScenes val.
# Usage: bash scripts/meformer/eval_moad_vov.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/moad_voxel0075_vov_1600x640_cbgs/epoch_20.pth}
python tools/test.py projects/MEFormer/configs/moad_voxel0075_vov_1600x640_cbgs.py "$CKPT" --work-dir work_dirs/eval/moad_voxel0075_vov_1600x640_cbgs
