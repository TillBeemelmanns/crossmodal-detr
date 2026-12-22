<div align="center">

# Cross-Modal DETR Models ported to MMDetection3D 1.x

**CMT, MEFormer and MoME for LiDAR-camera 3D Object Detection on nuScenes**

[![CMT](https://img.shields.io/badge/CMT-junjie18%2FCMT-181717.svg?logo=github)](https://github.com/junjie18/CMT)
[![MEFormer](https://img.shields.io/badge/MEFormer-hanchaa%2FMEFormer-181717.svg?logo=github)](https://github.com/hanchaa/MEFormer)
[![MoME](https://img.shields.io/badge/MoME-konyul%2FMoME-181717.svg?logo=github)](https://github.com/konyul/MoME)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow.svg)](https://huggingface.co/TillBeemelmanns/crossmodal-detr)

</div>

Detectors on one current mmdetection3d stack, trainable on a **single GPU** closely reproducing the original paper results.

| Project | Method | Upstream |
|---|---|---|
| [`projects/CMT`](projects/CMT) | Cross Modal Transformer: one DETR decoder over LiDAR and camera tokens | [junjie18/CMT](https://github.com/junjie18/CMT) |
| [`projects/MEFormer`](projects/MEFormer) | MoAD decodes with both sensors, LiDAR only and camera only; PME ensembles them | [hanchaa/MEFormer](https://github.com/hanchaa/MEFormer) |
| [`projects/MoME`](projects/MoME) | Routes each query to one of the three experts, for sensor failures | [konyul/MoME](https://github.com/konyul/MoME) |

All credit for the methods goes to the original authors.

## Results

nuScenes **val**, no test-time augmentation, no model ensemble.

| Model | Config | Modality | NDS | mAP | Paper NDS | Paper mAP |
|---|---|---|---|---|---|---|
| CMT | [lidar, voxel 0.075](projects/CMT/configs/cmt_lidar_voxel0075_cbgs.py) | L | **68.65** | **62.48** | 68.6 | 62.14 |
| CMT † | [camera, VoV](projects/CMT/configs/cmt_camera_vov_1600x640_cbgs.py) | C | **49.25** | **43.67** | 46.0 | 40.6 |
| CMT | [fusion, R50](projects/CMT/configs/cmt_fusion_voxel0100_r50_800x320_cbgs.py) | C+L | **70.62** | **67.74** | 70.8 | 67.9 |
| CMT | [fusion, VoV](projects/CMT/configs/cmt_fusion_voxel0075_vov_1600x640_cbgs.py) | C+L | **72.71** | **70.36** | 72.9 | 70.3 |
| MoAD | [R50](projects/MEFormer/configs/moad_voxel0100_r50_800x320_cbgs.py) | C+L | **71.02** | **68.33** | – | – |
| MoAD | [VoV](projects/MEFormer/configs/moad_voxel0075_vov_1600x640_cbgs.py) | C+L | **72.94** | **70.46** | 73.7 | 71.3 |
| MoME | [VoV, router re-fit](projects/MoME/configs/mome_voxel0075_vov_1600x640_cbgs.py) | C+L | **73.23** | **70.76** | 73.6 | 71.5 |
| MoME | authors' `mome.pth` | C+L | 73.16 | 70.71 | 73.6 | 71.5 |

† The camera config adds BEV flips and GridMask (see below).

* **CMT** LiDAR and fusion models match the paper within 0.2 NDS.
* **MoAD** VoV is 0.8 NDS below the paper. The R50 variant has no published number.
* **MEFormer with PME** (paper: 73.9 / 71.5) is not trained here. Its code and configs are included.
* **MoME** is **not** a full reproduction: 0.4 NDS below the paper. It is built on the authors'
  released checkpoint. Re-fitting the router, the only part trained in this stage, changes little, so
  the gap is not in the router.

**Sensor failure** (MoME, router re-fit, one sensor zeroed for the whole val split):

| Condition | NDS | mAP | Paper NDS |
|---|---|---|---|
| Clean | 73.23 | 70.76 | 73.6 |
| All cameras dropped | 68.80 | 62.54 | 69.5 |
| LiDAR dropped | 47.75 | 42.19 | 48.2 |

The other nuScenes-R corruptions are not included.

Evaluated with the Docker image of this repository (mmdet3d 1.4.0, PyTorch 2.7) on an NVIDIA
RTX PRO 6000. All training here (CMT, MoAD and the MoME router) ran on a single
NVIDIA H100 with mmdet3d 1.2.0, one seed each.
[Checkpoints and logs](https://huggingface.co/TillBeemelmanns/crossmodal-detr) are on Hugging Face
(see [Getting started](#getting-started)).

<details>
<summary><b>CMT true-positive errors</b> (lower is better)</summary>

| Model | mATE | mASE | mAOE | mAVE | mAAE |
|---|---|---|---|---|---|
| Lidar | 0.308 | 0.255 | 0.268 | 0.239 | 0.189 |
| Camera | 0.652 | 0.263 | 0.369 | 0.772 | 0.203 |
| Fusion R50 | 0.313 | 0.249 | 0.313 | 0.264 | 0.187 |
| Fusion VoV | 0.303 | 0.248 | 0.255 | 0.259 | 0.182 |

</details>

<details>
<summary><b>CMT per-class AP</b> (mean over the four distance thresholds)</summary>

| Class | L | C | C+L R50 | C+L VoV |
|---|---|---|---|---|
| car | 85.5 | 63.6 | 87.3 | 88.5 |
| truck | 58.0 | 38.2 | 64.1 | 67.2 |
| construction vehicle | 26.3 | 9.4 | 33.9 | 33.0 |
| bus | 71.3 | 49.2 | 75.8 | 79.1 |
| trailer | 44.1 | 22.0 | 43.5 | 48.0 |
| barrier | 67.4 | 56.9 | 71.4 | 73.0 |
| motorcycle | 68.5 | 43.2 | 75.9 | 79.7 |
| bicycle | 49.5 | 41.0 | 65.2 | 71.1 |
| pedestrian | 84.6 | 50.7 | 85.9 | 86.8 |
| traffic cone | 69.5 | 62.6 | 74.4 | 77.2 |

</details>

## What differs from the original CMT implementation

The goal was to match the paper, and the LiDAR and fusion models do (within 0.2 NDS). Their
augmentation, optimizer settings and LR/momentum schedules follow the original configs.

| | [junjie18/CMT](https://github.com/junjie18/CMT) | This repository |
|---|---|---|
| Stack | mmdet3d 1.0.0rc5, mmdet 2.24, mmcv 1.6, PyTorch 1.9, Python 3.8 | mmdet3d 1.x, mmcv 2.1, mmengine, PyTorch 2.7, Docker |
| Training hardware | 8 GPUs | 1 GPU, using gradient accumulation |
| Precision | fp16 with mmcv hooks | `AmpOptimWrapper` (fp16, dynamic loss scale); head and LiDAR encoder stay in fp32 |
| GT-database crops | visibility test indexes a corner row instead of the depth column ([`create_gt_database.py`](https://github.com/junjie18/CMT/blob/master/tools/data_converter/create_gt_database.py)) | tests the depth of all corners |
| GT-database build | separate full database | adds image crops to the standard mmdet3d database, one archive per sample |
| Crop quality | all crops are pasted | very small, distant or occluded crops are skipped (points are still pasted) |
| Checks | | augmentation projection tests, schedule comparison against mmcv 1.6, GT-paste visualisation |

**Camera-only recipe.** The config enables BEV flips (p = 0.5 per axis) and GridMask, which the
original camera config does not use. The result is 3.3 NDS and 3.1 mAP above the paper. We did not
run an ablation, so we cannot say how much each change contributes.

**Improved GT-paste compositing (ablation).** `UnifiedObjectSampleV2` paints crops with a z-buffer,
keeps their aspect ratio and feathers the edges. It did **not** improve accuracy with the R50 fusion
model (NDS 70.43 / mAP 67.50 against 70.62 / 67.74, one seed each), so it is off by default.

### Pitfalls when porting to 1.x

Found while porting; most apply to other 0.x projects too:

1. **`mmdet.PipelineSwitchHook` does nothing under `CBGSDataset`.** It sets `pipeline` on the
   wrapper, which never reads it, while logging that it switched. GT-paste then stays on for all 20
   epochs. [`GTPasteFadeHook`](projects/CMT/cmt/hooks.py) switches the inner dataset.
2. **The R50 recipe has batch size 32, not 16.** It is the only config with `samples_per_gpu=4`,
   although its comment says 2. Using its learning rate at a smaller batch diverges.
3. **The test pipeline needs `ResizeCropFlipImage`.** Without it, full-resolution images are fed to
   a model trained on crops. Nothing fails, only the score drops.
4. **mmdet3d's `cyclic-20e.py` passes momentum targets as absolute `eta_min`.** beta1 then goes
   0.9 → 0.895 → 1.0 instead of 0.9 → 0.805 → 0.9. These configs use `eta_min_ratio`.

The effect of the GT-paste fade is visible between epoch 15 and 20 (from the training logs):

| Model | mAP at epoch 15 (GT-paste on) | mAP at epoch 20 (after the fade) |
|---|---|---|
| Lidar | 54.17 | 62.49 |
| Fusion R50 | 59.81 | 67.77 |
| Fusion VoV | 63.91 | 70.35 |

## Getting started

**1. Build the image and start the container**

```bash
bash docker/build.sh                                     # image "crossmodal-detr"
bash docker/run.sh /path/to/nuscenes /path/to/work_dirs  # container "crossmodal-detr"
docker exec -it crossmodal-detr bash                                 # shell in /crossmodal-detr
```

**2. Prepare nuScenes**

Download [nuScenes](https://www.nuscenes.org/nuscenes#download) v1.0-trainval (`samples`, `sweeps`,
`maps`, `v1.0-trainval`), then inside the container:

```bash
bash scripts/create_data.sh
```

This writes the info files and the multimodal GT database (about 49 GB of image crops). The database
stores absolute paths, so build it where you train. Evaluation only needs the info files.

**3. Download the checkpoints** from [Hugging Face](https://huggingface.co/TillBeemelmanns/crossmodal-detr)
on the host, into the work dir mounted as `work_dirs/` (about 2.1 GB):

```bash
hf download TillBeemelmanns/crossmodal-detr --local-dir /path/to/work_dirs
```

For a single model, add `--include "cmt_fusion_voxel0100_r50_800x320_cbgs/*"` with the folder you need.
Each folder holds the final checkpoint, the training config and the logs. The checkpoints contain
weights only, so they are for evaluation and fine-tuning, not for resuming training. They are
released for non-commercial use (CC BY-NC-SA 4.0).

**4. Pretrained image backbones** (training only)

The camera and fusion models start from a pretrained image backbone. The original authors share them
on [Google Drive](https://drive.google.com/drive/folders/1wTdG7oG-l-nMa_400jBwJk4mEQmA_xl3?usp=sharing).

```bash
python tools/prepare_backbone.py fcos3d_vovnet_imgbackbone-remapped.pth \
    work_dirs/pretrained/fcos3d_vovnet_imgbackbone-remapped-wrapped.pth   # camera, VoV
python tools/prepare_backbone.py nuim_r50.pth \
    work_dirs/pretrained/nuim_r50_imgbackbone-remapped-wrapped.pth        # R50
```

The LiDAR model trains from scratch. The MoAD configs use the same two backbones. PME and MoME
start from a finished MoAD run, and the MoME re-fit from the authors'
[`mome.pth`](https://github.com/konyul/MoME) in `work_dirs/pretrained/`.

**5. Evaluate**

The evaluation scripts use the downloaded checkpoints by default. Pass a path to use another one.

```bash
bash scripts/cmt/eval_r50.sh
bash scripts/meformer/eval_moad_vov.sh
bash scripts/mome/eval.sh
```

**6. Train**

```bash
bash scripts/cmt/train_r50.sh
```

See [scripts/README.md](scripts/README.md) for all scripts and multi-GPU training.

## CMT training procedure

| | Lidar | Camera | Fusion R50 | Fusion VoV |
|---|---|---|---|---|
| Image backbone / input | none | VoVNet-99, 1600×640 | ResNet-50, 800×320 | VoVNet-99, 1600×640 |
| Image pretraining | none | FCOS3D | nuImages | FCOS3D |
| Voxel size [m] | 0.075 | none | 0.10 | 0.075 |
| Batch × accumulation | 4 × 4 = 16 | 4 × 4 = 16 | 4 × 8 = 32 | 4 × 4 = 16 |
| Base / peak LR | 1e-4 / 6e-4 | 1e-4 / 8e-4 | 1.4e-4 / 8.4e-4 | 1e-4 / 8e-4 |

* **Schedule:** 20 epochs with class-balanced resampling (CBGS). AdamW, cyclic LR with inverse
  cyclic momentum, peak at epoch 8, gradient clipping at norm 35.
* **15e + 5e:** LiDAR and fusion models use multimodal GT-paste for 15 epochs, then train 5 epochs
  without it.
* **Augmentation:** (LiDAR uses 10 sweeps) global rotation, scaling, BEV flips and translation (not camera-only) with
  matching camera extrinsics, image resize/crop/flip, GridMask, and modality masking for fusion.
* **No EMA.**
* **Do not use `--auto-scale-lr`.** Keep the recipe LR and reach the batch size by accumulation.

One run takes several days on one H100. Peak training memory was about 14 GB (R50 fusion, measured
with the V2 paste variant), 44 GB (camera) and 53 GB (VoV fusion).

## MoAD, PME and MoME training

| | MoAD R50 | MoAD VoV | PME | MoME router |
|---|---|---|---|---|
| Starts from | nuImages R50 | FCOS3D VoVNet | finished MoAD | MoAD or `mome.pth` |
| Trained | all | all | PME only | router only |
| Epochs | 20 | 20 | 6 | 2 |
| Effective batch | 16 | 16 | 32 | 16 |

MoAD supervises three decoder passes per step (fused, LiDAR only, camera only), so its loss is about
three times CMT's. It uses modality-agnostic decoding instead of CMT's modality masking. Details and
deliberate differences from upstream are in the [MEFormer](projects/MEFormer/README.md) and
[MoME](projects/MoME/README.md) READMEs.

## Tests

```bash
python -m pytest projects/CMT/tests/test_transform_3d.py       # augmentation geometry (needs pytest)
python projects/CMT/tests/check_cyclic_schedule.py             # LR/momentum against mmcv 1.6
python projects/CMT/tests/vis_gt_paste_fade.py \
    --config projects/CMT/configs/cmt_fusion_voxel0100_r50_800x320_cbgs.py \
    --index 3 --epochs 0 15                                    # GT-paste on and off
```

## License and acknowledgements

Released under the [Apache 2.0 license](LICENSE), like the original CMT. Code ported from
[MEFormer](projects/MEFormer/LICENSE) and [MoME](projects/MoME/LICENSE) keeps its MIT license.
The code builds on
[CMT](https://github.com/junjie18/CMT), [PETR](https://github.com/megvii-research/PETR),
[DETR3D](https://github.com/WangYueFt/detr3d), [UVTR](https://github.com/dvlab-research/UVTR)
(multimodal GT-paste) and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d).
