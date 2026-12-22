"""Numerically verify our LR/momentum schedules against the original mmcv hooks.

The original CMT recipe drives training with mmcv 1.6's
``CyclicLrUpdaterHook`` / ``CyclicMomentumUpdaterHook``::

    lr_config       = dict(policy='cyclic', target_ratio=(8, 1e-4),
                           cyclic_times=1, step_ratio_up=0.4)
    momentum_config = dict(policy='cyclic', target_ratio=(0.8947368421052632, 1),
                           cyclic_times=1, step_ratio_up=0.4)

We reproduce that with a pair of mmengine ``CosineAnnealingLR`` /
``CosineAnnealingMomentum`` phases per config. This script re-implements the
mmcv hooks verbatim (from the 1.6 source), drives OUR schedulers exactly the
way the mmengine runner does, and compares the two curves iteration by
iteration for every CMT config.

Alignment: mmcv sets the value in ``before_train_iter`` from ``runner.iter``,
so iteration k uses ``get_lr(k)``. mmengine's ParamSchedulerHook steps in
``after_train_iter``, so the value in force during iteration k is the one
after k steps. The comparison honours that (index k <-> k steps).

Note ``ParamSchedulerHook.after_train_iter`` steps on every DATA iteration and
is NOT gated by ``accumulative_counts`` (verified on mmengine 0.10.7), so
gradient accumulation does not stretch or compress the schedule.

Usage::

    python projects/CMT/tests/check_cyclic_schedule.py            # all configs
    python projects/CMT/tests/check_cyclic_schedule.py --iters-per-epoch 500
"""
import argparse
import glob
import os.path as osp
import sys
from math import cos, pi

sys.path.insert(
    0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..', '..')))

import numpy as np
import torch
from mmengine.config import Config
from mmengine.optim.scheduler import CosineAnnealingLR, CosineAnnealingMomentum

BASE_BETA1 = 0.9  # AdamW default; none of the CMT configs override betas


# --------------------------------------------------------------------------
# mmcv 1.6 reference implementation (verbatim logic, gamma=1 => scale=1)
# --------------------------------------------------------------------------
def annealing_cos(start, end, factor, weight=1.):
    cos_out = cos(pi * factor) + 1
    return end + 0.5 * weight * (start - end) * cos_out


def mmcv_cyclic(base_value, target_ratio, max_iters, step_ratio_up=0.4,
                cyclic_times=1, gamma=1.0):
    """CyclicLrUpdaterHook / CyclicMomentumUpdaterHook.get_* for every iter."""
    max_iter_per_phase = max_iters // cyclic_times
    iter_up_phase = int(step_ratio_up * max_iter_per_phase)
    phases = [
        [0, iter_up_phase, 1, target_ratio[0]],
        [iter_up_phase, max_iter_per_phase, target_ratio[0], target_ratio[1]],
    ]
    out = np.empty(max_iters, dtype=np.float64)
    for it in range(max_iters):
        curr_iter = it % max_iter_per_phase
        curr_cycle = it // max_iter_per_phase
        scale = gamma ** curr_cycle
        val = None
        for (start_iter, end_iter, start_ratio, end_ratio) in phases:
            if start_iter <= curr_iter < end_iter:
                if start_iter == 0:
                    end_ratio = 1 - scale + end_ratio * scale
                else:
                    start_ratio = 1 - scale + start_ratio * scale
                progress = curr_iter - start_iter
                val = annealing_cos(base_value * start_ratio,
                                    base_value * end_ratio,
                                    progress / (end_iter - start_iter))
                break
        out[it] = val
    return out


# --------------------------------------------------------------------------
# our mmengine schedulers, driven as the runner drives them
# --------------------------------------------------------------------------
def simulate_ours(param_scheduler, base_lr, iters_per_epoch, max_iters):
    """Return (lr[k], beta1[k]) = value in force during iteration k."""
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=base_lr, betas=(BASE_BETA1, 0.999))

    scheds = []
    for cfg in param_scheduler:
        cfg = dict(cfg)
        cls = {'CosineAnnealingLR': CosineAnnealingLR,
               'CosineAnnealingMomentum': CosineAnnealingMomentum}[cfg.pop('type')]
        assert cfg.pop('by_epoch', True) is True
        assert cfg.pop('convert_to_iter_based', False) is True
        # exactly what _ParamScheduler.build_iter_from_epoch does
        cfg['T_max'] = cfg['T_max'] * iters_per_epoch
        cfg['begin'] = int(cfg.get('begin', 0) * iters_per_epoch)
        cfg['end'] = int(cfg['end'] * iters_per_epoch)
        scheds.append(cls(opt, by_epoch=False, **cfg))

    lrs = np.empty(max_iters, dtype=np.float64)
    moms = np.empty(max_iters, dtype=np.float64)
    for k in range(max_iters):
        g = opt.param_groups[0]
        lrs[k] = g['lr']
        moms[k] = g['betas'][0]
        for s in scheds:          # ParamSchedulerHook steps them all
            s.step()
    return lrs, moms


def report(name, ours, theirs, unit=''):
    d = np.abs(ours - theirs)
    rel = d / np.maximum(np.abs(theirs), 1e-12)
    i = int(d.argmax())
    ok = rel.max() < 1e-6
    print(f'    {name:9s} max|abs|={d.max():.3e}  max|rel|={rel.max():.3e} '
          f'(at iter {i}: ours={ours[i]:.6e} theirs={theirs[i]:.6e})  '
          f'{"OK" if ok else "*** MISMATCH ***"}{unit}')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters-per-epoch', type=int, default=1000,
                    help='only affects resolution; the curves are scale-free')
    ap.add_argument('--configs', nargs='*', default=None)
    args = ap.parse_args()

    files = args.configs or sorted(
        glob.glob('projects/CMT/configs/cmt_*.py'))
    all_ok = True
    for f in files:
        cfg = Config.fromfile(f)
        ps = cfg.get('param_scheduler')
        if not ps or not any('Cosine' in s['type'] for s in ps):
            continue
        lr_cfgs = [s for s in ps if s['type'] == 'CosineAnnealingLR']
        mom_cfgs = [s for s in ps if s['type'] == 'CosineAnnealingMomentum']
        if len(lr_cfgs) != 2 or len(mom_cfgs) != 2:
            print(f'{osp.basename(f)}: not a 2-phase cyclic schedule, skipped')
            continue

        base_lr = cfg.optim_wrapper.optimizer.lr
        epochs = cfg.train_cfg.max_epochs
        ipe = args.iters_per_epoch
        max_iters = epochs * ipe

        # what the original recipe would be, read off OUR config
        lr_ratio = (lr_cfgs[0]['eta_min_ratio'], lr_cfgs[1]['eta_min_ratio'])
        mom_ratio = (mom_cfgs[0]['eta_min_ratio'], mom_cfgs[1]['eta_min_ratio'])
        step_ratio_up = lr_cfgs[0]['end'] / epochs

        print(f'\n{osp.basename(f)}')
        print(f'    base_lr={base_lr:.2e} epochs={epochs} '
              f'target_ratio(lr)={lr_ratio} target_ratio(mom)={mom_ratio} '
              f'step_ratio_up={step_ratio_up}')

        ours_lr, ours_mom = simulate_ours(ps, base_lr, ipe, max_iters)
        ref_lr = mmcv_cyclic(base_lr, lr_ratio, max_iters, step_ratio_up)
        ref_mom = mmcv_cyclic(BASE_BETA1, mom_ratio, max_iters, step_ratio_up)

        all_ok &= report('lr', ours_lr, ref_lr)
        all_ok &= report('momentum', ours_mom, ref_mom)
        pk = int(ref_lr.argmax())
        print(f'    peak lr {ref_lr[pk]:.3e} at iter {pk}/{max_iters} '
              f'(epoch {pk/ipe:.2f});  final lr {ref_lr[-1]:.3e};  '
              f'beta1 {ours_mom[0]:.4f} -> {ours_mom.min():.4f} -> '
              f'{ours_mom[-1]:.4f}')

    print('\nOVERALL:', 'PASS — schedules match the mmcv reference'
          if all_ok else 'FAIL — see mismatches above')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
