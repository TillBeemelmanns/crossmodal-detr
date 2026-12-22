#!/usr/bin/env bash
# Evaluate cmt_camera_vov_1600x640_cbgs on nuScenes val.
# Usage: bash scripts/cmt/eval_camera.sh [checkpoint]
cd "$(dirname "$0")/../.."
CKPT=${1:-work_dirs/cmt_camera_vov_1600x640_cbgs/epoch_20.pth}
python tools/test.py projects/CMT/configs/cmt_camera_vov_1600x640_cbgs.py "$CKPT" --work-dir work_dirs/eval/cmt_camera_vov_1600x640_cbgs
