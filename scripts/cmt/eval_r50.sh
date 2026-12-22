#!/usr/bin/env bash
# Evaluate cmt_fusion_voxel0100_r50_800x320_cbgs on nuScenes val.
# Usage: bash scripts/cmt/eval_r50.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/cmt_fusion_voxel0100_r50_800x320_cbgs/epoch_20.pth}
python tools/test.py projects/CMT/configs/cmt_fusion_voxel0100_r50_800x320_cbgs.py "$CKPT" --work-dir work_dirs/eval/cmt_fusion_voxel0100_r50_800x320_cbgs
