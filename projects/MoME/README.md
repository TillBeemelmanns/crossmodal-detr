# MoME (mmdet3d 1.x port)

**Resilient Sensor Fusion under Adverse Sensor Failures via Multi-Modal Expert
Fusion** — Park, Kim, Kim, Choi. CVPR 2025.
[upstream](https://github.com/konyul/MoME) (mmdet3d 0.x / mmcv 1.6)

Ported to mmdet3d 1.x on top of the MEFormer and CMT packages. Results are in the
[main README](../../README.md#results).

## Targets

nuScenes val (clean) and nuScenes-R (failures), from the upstream README:

| | Clean | Beam Red. (4) | LiDAR Drop | Limited FoV (±60) | Object Failure | View Drop | Occlusion |
|---|---|---|---|---|---|---|---|
| NDS | 73.6 | 63.0 | 48.2 | 58.3 | 71.0 | 69.5 | 70.5 |

These are the paper's numbers. `configs/failure_case/` covers the two total-failure columns (View Drop =
`mome_camera_drop`, LiDAR Drop = `mome_lidar_drop`). The graded corruptions
(beam reduction, limited FoV, object failure, occlusion) come from the
external [nuScenes-R](https://github.com/ADLab-AutoDrive/lidar-camera-robust-benchmark)
/ [nuScenes-C](https://github.com/thu-ml/3D_Corruptions_AD) benchmarks and are
not part of this port.

## What MoME adds

MEFormer's MoAD runs **every** query through all three experts (fused /
LiDAR-only / camera-only) and supervises each. MoME instead routes **each
query to exactly one expert**, chosen per query by an **Adaptive Query
Router**:

1. **Locality-Aware Mask (LAM).** Each query's reference point is projected
   into the images (first camera whose FoV contains it) and onto the BEV grid.
   A single cross-attention layer is then masked down to a window around those
   two projections — 15×15 of the 40×100 per-view image grid, 5×5 of the
   180×180 BEV grid. Reading only the tokens *where the query actually lands*
   is what lets one layer judge whether the camera evidence, the LiDAR
   evidence, or both are trustworthy **there** rather than globally.
2. **Router head.** `selected_cls: Linear(256 → 3)` turns that into three
   logits per query, supervised by cross-entropy against a one-hot
   `modalmask` written by `MoMEModalMask3D` — which is CMT's `ModalMask3D`
   (25% of samples lose their images, 25% their points) plus a label saying
   which failure it just simulated.
3. **Routed decoding.** For expert *i*, gather the queries with `argmax == i`,
   run the shared decoder on just those, scatter back into a zero tensor. The
   head recovers them by picking the non-zero rows.

## Layout and code reuse

MoME's 0.x plugin differs from MEFormer's by three new files and a 4-line
change to `ModalMask3D` — nothing else. So this package holds only that:

```
projects/MoME/
├── configs/
│   ├── mome_voxel0075_vov_1600x640_cbgs.py
│   └── failure_case/{mome_camera_drop,mome_lidar_drop}.py
└── mome/
    ├── mome.py           MoMEDetector          — subclass of CmtDetector, no new logic
    ├── med.py            MultiExpertDecoding   — subclass of MEFormerHead, 2 methods overridden
    ├── multi_expert.py   MultiExpert           — subclass of MOADTransformer, adds AQR + LAM
    └── transform_3d.py   MoMEModalMask3D       — ModalMask3D + the router's label
```

Configs import all three packages:

```python
custom_imports = dict(imports=[
    'projects.CMT.cmt', 'projects.MEFormer.meformer', 'projects.MoME.mome'])
```

## Training is a third stage

MoME stacks on MoAD the same way PME does: `FreezeWeightHook` trains **only**
`pts_bbox_head.transformer.encoder` and `.selected_cls` (16 tensors, 0.9 M parameters) and loads
everything else from a finished MoAD run.

```bash
bash scripts/mome/train_vov.sh      # router on top of work_dirs/moad_voxel0075_vov_1600x640_cbgs
bash scripts/mome/train_refit.sh    # router re-fit, starting from the authors' mome.pth
```

The reported result is the re-fit. For it, put `mome.pth` from the
[upstream repository](https://github.com/konyul/MoME) into `work_dirs/pretrained/`.

Schedule: upstream's config says `total_epochs=6`, but the released checkpoint's optimizer state
stops at step 16014, about 2.1 epochs at their batch size, matching the "2 Epochs" in their README.
This port uses 2.

## Deliberate differences from upstream

| | upstream | here | why |
|---|---|---|---|
| hard-coded geometry | `40*100`, `6` views, `180*180`, `+54.0`, `180/108` inline | derived from the feature tensors and `pc_range` | identical values for the vov config, but a different voxel size or crop now fails loudly instead of silently routing queries to the wrong cells |
| router projection dtype | inherits ambient autocast | forced fp32 | the flat token indices reach 24 000 and fp16 cannot represent integers above 2 048 exactly — under AMP this silently mis-routes |
| `ModalMask3D` | edited in place | separate `MoMEModalMask3D` | leaves CMT's transform unchanged |
| test batch size | implicit | `batch_size=1` + an assert in the head | upstream's routed-query gather indexes `[-1]` into the batch; with >1 sample per GPU the samples keep different numbers of slots and cannot be stacked |
| `visualize_queries` | defined in the head | not ported | dead code — never called; it is the only reason `points` was threaded into the head |
| `cfa_mq_idx` DN branch | in `_dn_loss_single_task` | not ported | dead code — nothing ever sets the key, and it reads `self.ensemble`, which this head does not have, so it would raise if it fired |
| `modalmask` at test time | left `[1,0,0]` even when a sensor is zeroed | same | kept faithful; the label is only read to build the training loss, so it is provably inert at test time |

## The released checkpoint does not quite match the released code

`mome.pth` contains **84 tensors the public code cannot consume**:
`mlp.{0,1,3}` and `mlpv2.{0,1,3}` on every transformer layer (6 decoder + 1
encoder × 12). They are absent from `PETRTransformerDecoderLayer` in every one
of CMT / MEFormer / MoME, and `mlpv2` appears nowhere in the MoME repository —
they are leftovers from an unreleased variant.

They are inert, and this is checkable rather than assumed:

- every one of them sits at **Xavier initialisation** (measured std within
  0.6 % of `sqrt(6/(fan_in+fan_out))/sqrt(3)`), while the decoder, embeddings
  and task heads are clearly trained (0.77–2.44× that);
- `mlp.3.bias` is **exactly zero**;
- the checkpoint's optimizer state holds **exactly 16 parameter entries**,
  which is precisely `encoder` (14) + `selected_cls` (2) — the public
  `FreezeWeight` list, with no room for `mlp`/`mlpv2`.

So they were present in the module at training time but frozen. Loading the
checkpoint into this port yields **0 missing keys, 0 shape mismatches, 100 %
of the model's 1036 tensors matched**, plus those 84 as harmless
"unexpected key" warnings.

## A latent CMT bug

`CmtDetector.add_lidar2img` nests `img_shape` when the pipeline already supplies one shape per view,
as `ResizeCropFlipImage` does. The CMT and MEFormer heads only use `pad_shape`, so it has no effect
there. MoME's router reads `pad_shape` too; both are equal for every config here.

## License

Upstream MoME is released under the [MIT license](LICENSE).
