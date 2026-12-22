#!/usr/bin/env bash
# Start the container "crossmodal-detr" in the background.
#
# Usage: bash docker/run.sh <nuscenes_dir> <work_dir>
#   nuscenes_dir  nuScenes root (v1.0-trainval, samples, sweeps, maps, *.pkl info files)
#   work_dir      checkpoints and outputs (created if missing)
#
# Mounts: repository -> /crossmodal-detr
#         nuscenes_dir -> /crossmodal-detr/data/nuscenes
#         work_dir     -> /crossmodal-detr/work_dirs
# Attach with: docker exec -it crossmodal-detr bash
set -e
if [ $# -ne 2 ]; then
    echo "Usage: bash docker/run.sh <nuscenes_dir> <work_dir>"; exit 1
fi
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NUSCENES_DIR="$(realpath "$1")"
mkdir -p "$2"
WORK_DIR="$(realpath "$2")"

docker run \
--name crossmodal-detr \
--gpus all \
--shm-size=32g \
--rm \
-it \
-d \
--mount type=bind,source="${REPO_DIR}",target=/crossmodal-detr \
--mount type=bind,source="${NUSCENES_DIR}",target=/crossmodal-detr/data/nuscenes \
--mount type=bind,source="${WORK_DIR}",target=/crossmodal-detr/work_dirs \
crossmodal-detr
