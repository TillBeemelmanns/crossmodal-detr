# Scripts

Run inside the container; each script changes to the repository root.

```
scripts/
├── create_data.sh              nuScenes info files and the multimodal GT database
├── cmt/
│   ├── train_{lidar,camera,r50,vov}.sh
│   └── eval_{lidar,camera,r50,vov}.sh
├── meformer/
│   ├── train_moad_{r50,vov}.sh     first stage
│   ├── train_pme_{r50,vov}.sh      second stage, needs the MoAD epoch_20.pth
│   └── eval_moad_{r50,vov}.sh
└── mome/
    ├── train_vov.sh                router, from a MoAD run
    ├── train_refit.sh              router, from the released MoME checkpoint
    └── eval.sh, eval_camera_drop.sh, eval_lidar_drop.sh
```

Evaluation scripts take an optional checkpoint argument.

Training scripts run on one GPU and resume automatically. Do not reuse a work dir for a new
experiment: training resumes the old run and `max_keep_ckpts=3` deletes its checkpoints.

Extra arguments of the train scripts go to `tools/train.py`. For multi-GPU training,
use `tools/dist_train.sh` and divide the accumulation count by the number of GPUs:

```bash
bash tools/dist_train.sh projects/CMT/configs/cmt_fusion_voxel0075_vov_1600x640_cbgs.py 4 \
    --cfg-options optim_wrapper.accumulative_counts=1
```
