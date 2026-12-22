# MEFormer (mmdet3d 1.x port)

**Robust Multimodal 3D Object Detection via Modality-Agnostic Decoding and
Proximity-based Modality Ensemble** — Cha, Joo, Park, Lee, Kim, Kim.
[upstream](https://github.com/hanchaa/MEFormer) (mmdet3d 0.x / mmcv 1.6)

Ported to mmdet3d 1.x on top of the CMT package in `projects/CMT/`. Results are in the
[main README](../../README.md#results).

**Training has two stages.** The `moad_*` configs train MoAD (MEFormer without PME). The
`meformer_*` configs then freeze everything except PME (`pts_bbox_head.ensemble`) and load
`work_dirs/moad_*/epoch_20.pth`. Only the first stage has been trained in this repository; the PME
stage builds and runs a training step, but has no checkpoint or result yet.

```bash
bash scripts/meformer/train_moad_vov.sh        # stage 1, 20 CBGS epochs
bash scripts/meformer/train_pme_vov.sh    # stage 2, 6 epochs
```

## What the model adds over CMT

CMT decodes 900 queries once, against the concatenation of BEV and RV tokens.

**MoAD** (`MOADTransformer`) runs the *same* decoder three times per training
step, over three different memories — `fused` (BEV+RV), `bev`, `img` — and
supervises each separately, so the loss dict carries `loss_cls_fused`,
`loss_cls_bev`, `loss_cls_img` and so on. The decoder therefore cannot become
dependent on either sensor, which is where the robustness in the paper title
comes from. Inference uses only the `fused` path. Two extras: a learned
per-modality type embedding added to the queries, and (VoVNet config only) a
camera-pose embedding that modulates the RV values on the `img` path.

**PME** (`PMETransformer`) is a single extra cross-attention layer that fuses
the three query sets: the `fused` queries are the query, all modalities'
queries are the key/value, positions are sinusoidal embeddings of each query's
*predicted BEV centre*, and the attention logits get an additive bias equal to
the pairwise centre distance rescaled by two learned scalars. A fused
detection thus preferentially attends to the same object as seen by the other
modalities. Its own task heads re-predict the boxes.

## Layout and code reuse

Diffing the two upstream repos, MEFormer **is** CMT outside four files —
everything else differs only by import ordering and reflowed lines. So this
package contains only what is new:

```
projects/MEFormer/
├── configs/            4 configs (moad|meformer x vov|r50)
└── meformer/
    ├── meformer.py           MEFormerDetector  — subclass of CmtDetector, no new logic
    ├── meformer_head.py      MEFormerHead      — subclass of CmtHead, 3 methods overridden
    ├── moad_transformer.py   MOADTransformer   — new
    ├── pme_transformer.py    PMETransformer    — new
    └── hooks.py              FreezeWeightHook  — new
```

Everything else is imported from `projects.CMT.cmt`: `VoVNet`, `CPFPN`,
`SPConvVoxelization`, `GridMask`, `PETRTransformerDecoder(Layer)`,
`PETRMultiheadFlashAttention`, `SeparateTaskHead`, `MultiTaskBBoxCoder`,
`HungarianAssigner3D`, `BBox3DL1Cost`, `FocalLossCost`, `GTPasteFadeHook`,
`UnifiedDataBaseSampler`, and the whole `transform_3d` pipeline. Configs must
import **both** packages:

```python
custom_imports = dict(imports=['projects.CMT.cmt', 'projects.MEFormer.meformer'])
```

`MEFormerHead` overrides exactly three things; everything that produces a
number — DN preparation, the RV/BEV positional embeddings, target assignment,
every loss function, `get_bboxes` — is inherited from `CmtHead` unchanged:

1. `__init__` — optionally builds the PME module.
2. `forward` — one decoder output per modality, concatenated along the query
   axis for a single task-head call, then split back apart.
3. `loss_by_feat` — runs the parent's loss once per modality and suffixes the
   keys, reproducing upstream's names exactly.

## Deliberate differences from upstream

| | upstream | here | why |
|---|---|---|---|
| fp16 exclusions | `CustomFp16OptimizerHook(custom_fp16=...)` | `fp32_head=True`, `fp32_pts_encoders=True` | same three modules, via AMP autocast instead of a custom mmcv hook |
| GT-paste fade | `DropGTSamplingHook(drop_epoch=15)` | `GTPasteFadeHook(switch_epoch=15)` | identical epoch semantics; ours asserts it actually reached a dataset owning a `pipeline` (mmdet's `PipelineSwitchHook` silently does nothing under CBGS) |
| PME freezing | `FreezeWeight` | `FreezeWeightHook` | same allow-list semantics; ours asserts each prefix matched something and logs counts instead of thousands of names |
| batch | 8 GPU × 2 (stage 1) / × 4 (stage 2) | 1 GPU × 4 + `accumulative_counts` 4 / 8 | reaches the same effective batch, so the recipe LR applies unchanged. Never `--auto-scale-lr` |
| GT database | `nuscenes_dbinfos_train.pkl` | unified DB + `img_crop_filter` | the multimodal DB this repository builds; the filter drops tiny/far/occluded image crops (their points are still pasted) |
| `rv_box_mask` | branch in `MultiTaskBBoxCoder.decode` | not ported | dead code upstream — nothing ever writes that key, so CMT's coder is reused as-is |
| PME warmup | mmcv `warmup='linear', warmup_iters=1000` | `LinearLR` listed **last** in `param_scheduler` | mmengine's `CosineAnnealingLR` is recursive, so a warmup placed *before* it gets folded into the cosine's recursion every step |

One change was needed in the CMT package: `PETRTransformerDecoderLayer` asserted an
exactly-6-element `operation_order`, which rejects PME's cross-attention-only layer. It is now a
subset check; upstream MEFormer removes the assertion.

## Known upstream quirk, fixed here

`MEFormerHead.forward_single` reassigns the shared `modalities` /
`num_queries_per_modality` inside the per-task loop, so with more than one
task the PME ensemble would only run for task 0. nuScenes MEFormer uses a
single 10-class task, so it never fires upstream; this port keeps them
per-task local.

## License

Upstream MEFormer is released under the [MIT license](LICENSE).
