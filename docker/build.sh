#!/usr/bin/env bash
# Build the Docker image "crossmodal-detr".
cd "$(dirname "${BASH_SOURCE[0]}")" && docker build -f Dockerfile -t crossmodal-detr .
