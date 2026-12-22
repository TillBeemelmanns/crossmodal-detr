#!/usr/bin/env bash
# Train cmt_fusion_voxel0075_vov_1600x640_cbgs on one GPU (gradient accumulation to the recipe batch).
# Resumes if the work dir already holds a checkpoint.
cd "$(dirname "$0")/../.."
WORK_DIR=work_dirs/cmt_fusion_voxel0075_vov_1600x640_cbgs
RESUME=""
[ -f "$WORK_DIR/last_checkpoint" ] && RESUME="--resume"
python tools/train.py projects/CMT/configs/cmt_fusion_voxel0075_vov_1600x640_cbgs.py --work-dir "$WORK_DIR" $RESUME "$@"
