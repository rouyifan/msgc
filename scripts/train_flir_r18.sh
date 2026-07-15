#!/usr/bin/env bash
set -euo pipefail

python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r18vd_24e_flir3c_msgc.yml \
  -t weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  -d cuda \
  --seed 3407 \
  --use-amp
