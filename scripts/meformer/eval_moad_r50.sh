#!/usr/bin/env bash
# Evaluate moad_voxel0100_r50_800x320_cbgs on nuScenes val.
# Usage: bash scripts/meformer/eval_moad_r50.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/moad_voxel0100_r50_800x320_cbgs/epoch_20.pth}
python tools/test.py projects/MEFormer/configs/moad_voxel0100_r50_800x320_cbgs.py "$CKPT" --work-dir work_dirs/eval/moad_voxel0100_r50_800x320_cbgs
