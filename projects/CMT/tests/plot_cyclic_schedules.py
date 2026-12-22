"""Plot LR and AdamW-beta1 trajectories of the cyclic schedules.

Compares, over one 20-epoch training run:
  * upstream mmdet3d `configs/_base_/schedules/cyclic-20e.py` (LR ratio 10;
    momentum passed as ABSOLUTE eta_min -- the port bug: beta1 drifts to 1.0),
  * the CMT bs4 configs in this repo (LR peak ratio 2, i.e. 2e-4; momentum
    via eta_min_ratio, faithful to the original mmcv cyclic hooks),
  * the original mmcv CyclicLrUpdaterHook / CyclicMomentumUpdaterHook math
    (closed form) as a reference -- our momentum curve must sit exactly on it.

The curves are produced by stepping REAL mmengine schedulers exactly like
mmengine's ParamSchedulerHook does (every scheduler is stepped every iter;
each gates itself on an internal global step), so this plots what training
actually does, not what the config comments claim.

Usage:
    python projects/CMT/tools/plot_cyclic_schedules.py [--out cyclic_schedules.png]
"""
import argparse
import math
import warnings

import matplotlib.pyplot as plt
import torch
from mmengine.optim.scheduler import CosineAnnealingLR, CosineAnnealingMomentum

EPOCHS = 20
UP_EPOCHS = 8  # int(round(0.4 * 20)), step_ratio_up=0.4
BASE_LR = 1e-4
BASE_BETA1 = 0.9  # AdamW default; none of the configs set betas

# palette: categorical slots 1-2 (validated), neutral ink for the reference
C_UPSTREAM = '#2a78d6'
C_OURS = '#1baf7a'
C_REF = '#444444'


def simulate(lr_entries, mom_entries, iters_per_epoch):
    """Run mmengine schedulers the way ParamSchedulerHook does."""
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=BASE_LR)

    def build(cls, entries):
        return [
            cls(opt, by_epoch=False,
                T_max=e['T_max'] * iters_per_epoch,
                begin=e['begin'] * iters_per_epoch,
                end=e['end'] * iters_per_epoch,
                **{k: v for k, v in e.items()
                   if k in ('eta_min', 'eta_min_ratio')})
            for e in entries
        ]

    scheds = build(CosineAnnealingLR, lr_entries)
    scheds += build(CosineAnnealingMomentum, mom_entries)
    lrs, moms = [], []
    for _ in range(EPOCHS * iters_per_epoch):
        for s in scheds:  # step ALL schedulers every iter, like the hook
            s.step()
        group = opt.param_groups[0]
        lrs.append(group['lr'])
        moms.append(group['betas'][0])
    return lrs, moms


def mmcv_cyclic(base, target_ratio, iters_per_epoch):
    """Closed form of the original mmcv Cyclic*UpdaterHook (cyclic_times=1)."""
    total = EPOCHS * iters_per_epoch
    iter_up = int(0.4 * total)

    def annealing_cos(start, end, factor):
        return end + 0.5 * (start - end) * (math.cos(math.pi * factor) + 1)

    vals = []
    for i in range(1, total + 1):
        if i < iter_up:
            vals.append(annealing_cos(base, base * target_ratio[0], i / iter_up))
        else:
            vals.append(annealing_cos(base * target_ratio[0], base * target_ratio[1],
                                      (i - iter_up) / (total - iter_up)))
    return vals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='cyclic_schedules.png')
    parser.add_argument('--iters-per-epoch', type=int, default=200,
                        help='only affects curve smoothness, not shape')
    args = parser.parse_args()
    ipe = args.iters_per_epoch

    warnings.filterwarnings('ignore')  # torch "step before optimizer.step()"

    phases = dict(up=dict(T_max=UP_EPOCHS, begin=0, end=UP_EPOCHS),
                  down=dict(T_max=EPOCHS - UP_EPOCHS, begin=UP_EPOCHS, end=EPOCHS))

    # upstream cyclic-20e.py: LR ratio 10 inlined as absolute values (correct),
    # momentum ratios passed as absolute eta_min (the bug)
    lr_up, mom_up = simulate(
        [dict(**phases['up'], eta_min=BASE_LR * 10),
         dict(**phases['down'], eta_min=BASE_LR * 1e-4)],
        [dict(**phases['up'], eta_min=0.85 / 0.95),
         dict(**phases['down'], eta_min=1)], ipe)

    # this repo's CMT bs4 configs: everything as eta_min_ratio
    lr_ours, mom_ours = simulate(
        [dict(**phases['up'], eta_min_ratio=2),
         dict(**phases['down'], eta_min_ratio=1e-4)],
        [dict(**phases['up'], eta_min_ratio=0.85 / 0.95),
         dict(**phases['down'], eta_min_ratio=1)], ipe)

    # original mmcv hooks, closed form (LR shown for our target_ratio)
    lr_ref = mmcv_cyclic(BASE_LR, (2, 1e-4), ipe)
    mom_ref = mmcv_cyclic(BASE_BETA1, (0.85 / 0.95, 1), ipe)

    x = [i / ipe for i in range(1, EPOCHS * ipe + 1)]  # epochs
    fig, (ax_lr, ax_mom) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw=dict(hspace=0.12))

    ax_lr.plot(x, lr_up, color=C_UPSTREAM, lw=1.8,
               label='upstream cyclic-20e.py (ratio 10, peak 1e-3)')
    ax_lr.plot(x, lr_ours, color=C_OURS, lw=1.8,
               label='CMT bs4 configs (ratio 2, peak 2e-4)')
    ax_lr.plot(x, lr_ref, color=C_REF, lw=1.2, ls='--',
               label='original mmcv hook, ratio 2 (closed form)')
    ax_lr.set_yscale('log')
    ax_lr.set_ylabel('learning rate')
    ax_lr.set_title('Cyclic schedule over 20 epochs (base lr 1e-4, AdamW beta1 0.9)')

    ax_mom.plot(x, mom_up, color=C_UPSTREAM, lw=1.8,
                label='upstream cyclic-20e.py (eta_min absolute — BUG)')
    ax_mom.plot(x, mom_ours, color=C_OURS, lw=1.8,
                label='CMT configs (eta_min_ratio)')
    ax_mom.plot(x, mom_ref, color=C_REF, lw=1.2, ls='--',
                label='original mmcv hook (closed form)')
    ax_mom.set_ylabel('AdamW beta1 (momentum)')
    ax_mom.set_xlabel('epoch')
    ax_mom.annotate('drifts to 1.0 at training end', xy=(EPOCHS, mom_up[-1]),
                    xytext=(13.4, 0.955), fontsize=9, color=C_UPSTREAM,
                    arrowprops=dict(arrowstyle='-', color=C_UPSTREAM, lw=0.8))
    ax_mom.annotate('0.805 at LR peak', xy=(UP_EPOCHS, min(mom_ours)),
                    xytext=(9.1, 0.812), fontsize=9, color=C_OURS)

    for ax in (ax_lr, ax_mom):
        ax.legend(fontsize=9, frameon=False)
        ax.grid(True, alpha=0.25, lw=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.axvline(UP_EPOCHS, color='#999999', lw=0.8, ls=':')
    ax_lr.text(UP_EPOCHS + 0.15, 1e-5, 'LR peak (epoch 8)',
               fontsize=8, color='#777777')

    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print(f'wrote {args.out}')
    # our momentum curve must match the original hook exactly
    err = max(abs(a - b) for a, b in zip(mom_ours, mom_ref))
    print(f'max |ours - original hook| (momentum): {err:.2e}')


if __name__ == '__main__':
    main()
