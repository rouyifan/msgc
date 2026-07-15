#!/usr/bin/env bash
set -euo pipefail

mkdir -p weights
curl -L \
  https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  -o weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth
