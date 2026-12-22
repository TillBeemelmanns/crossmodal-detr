#!/usr/bin/env bash
# Train cmt_fusion_voxel0100_r50_800x320_cbgs on one GPU (gradient accumulation to the recipe batch).
# Resumes if the work dir already holds a checkpoint.
cd "$(dirname "$0")/../.."
WORK_DIR=work_dirs/cmt_fusion_voxel0100_r50_800x320_cbgs
RESUME=""
[ -f "$WORK_DIR/last_checkpoint" ] && RESUME="--resume"
python tools/train.py projects/CMT/configs/cmt_fusion_voxel0100_r50_800x320_cbgs.py --work-dir "$WORK_DIR" $RESUME "$@"
