#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT="${1:?Usage: bash scripts/eval_flir_r18.sh path/to/checkpoint.pth}"

python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r18vd_24e_flir3c_msgc.yml \
  -r "${CHECKPOINT}" \
  -d cuda \
  --test-only
