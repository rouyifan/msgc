# MSGC-RTDETR

Official PyTorch implementation of **Modality-Scale Graph Calibration (MSGC)** for RGB-infrared object detection. The detector is built on RT-DETRv2 with a ResNet-18-vd backbone.

This repository contains the code and configuration required to train and evaluate the main MSGC model on the complete dataset split. Model weights, ResNet-34 experiments, ablation variants, and validation-set filtering are not included.

## Method Overview

MSGC calibrates paired RGB and infrared features at three detector scales.

1. **Frequency-aware node description** constructs six compact modality-scale nodes from global average pooling, global maximum pooling, and FFT-based low/high-frequency energy ratios.
2. **Relation-aware graph reasoning** propagates information through self, adjacent-scale, and same-scale cross-modal relations using single-head graph attention.
3. **Grouped residual calibration** predicts 16-group RGB/IR weights and injects the graph-guided fusion feature through a bounded residual path.

The three calibrated feature maps are passed to the standard RT-DETRv2 HybridEncoder and decoder.

## Installation

```bash
git clone https://github.com/<YOUR_USERNAME>/MSGC-RTDETR.git
cd MSGC-RTDETR

conda create -n msgc python=3.10 -y
conda activate msgc
pip install -r requirements.txt
```

The code is based on the official [RT-DETR](https://github.com/lyuwenyu/RT-DETR) PyTorch implementation. The tested setup uses PyTorch 2.x and CUDA.

## Dataset

Prepare aligned RGB and infrared images with matching filenames and YOLO-format labels:

```text
data/flir/
├── visible/
│   ├── train/
│   └── val/
├── infrared/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Each label line must follow:

```text
class_id center_x center_y width height
```

Coordinates are normalized to `[0, 1]`. RGB, infrared, and label files belonging to one sample must share the same stem. The default class order is `person`, `car`, and `bicycle`; update `class_names` and `num_classes` in the dataset configuration when using another label mapping.

No training or validation images are removed by this repository.

## Pretrained Initialization

Download the official RT-DETRv2 ResNet-18 COCO checkpoint and place it at:

```text
weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth
```

It can be downloaded directly with:

```bash
bash scripts/download_r18_coco_pretrained.sh
```

The single-backbone checkpoint is mapped to both RGB and infrared backbones during tuning. This initialization checkpoint is not distributed in this repository.

## Training

The released configuration directly records the reproduction setup: 24 epochs, total batch size 16, seed 3407, 500-step warm-up, learning-rate decay at epoch 17, and augmentation-policy transition at epoch 18.

```bash
bash scripts/train_flir_r18.sh
```

Equivalent command:

```bash
python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r18vd_24e_flir3c_msgc.yml \
  -t weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  -d cuda \
  --seed 3407 \
  --use-amp
```

For multi-GPU training, use the distributed launch procedure provided by RT-DETR and keep the configured `total_batch_size` unchanged for a comparable run.

## Evaluation

```bash
bash scripts/eval_flir_r18.sh path/to/checkpoint.pth
```

Evaluation uses the complete validation split configured under `data/flir/visible/val`, `data/flir/infrared/val`, and `data/flir/labels/val`. Metrics follow COCO-style bounding-box evaluation.

## Main Configuration

| Item | Value |
| --- | --- |
| Backbone | Dual ResNet-18-vd |
| Input size | 640 x 640 |
| Decoder queries | 300 |
| Decoder layers | 3 |
| MSGC node dimension | 128 |
| MSGC groups | 16 |
| Graph layers | 1 |
| Edge dropout | 0.1 |
| Residual range | 0.15 |
| Initial residual strength | 0.02 |

## Repository Scope

This public release is intentionally limited to the main ResNet-18 MSGC model and its complete-data training/evaluation path. It does not include trained checkpoints, private datasets, ResNet-34 runs, auxiliary experimental modules, ablation launchers, or sample-exclusion utilities.

## Acknowledgement

This project is derived from RT-DETR and retains its Apache-2.0 license. We thank the RT-DETR authors for releasing their implementation.

## Citation

The paper citation will be added after publication.
