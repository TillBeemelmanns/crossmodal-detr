"""Hooks for the MEFormer training recipe."""
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class FreezeWeightHook(Hook):
    """Freeze everything except parameters under the given name prefixes.

    Used by the PME stage (``meformer_*`` configs): MoAD is already trained,
    so only ``pts_bbox_head.ensemble`` is finetuned for 6 more epochs.
    ``finetune_weight`` is an ALLOW-list of ``named_parameters()`` prefixes —
    every parameter that does not start with one of them gets
    ``requires_grad=False``.

    Port of upstream's ``FreezeWeight``. Two differences, both deliberate:

    - it asserts that each prefix matched something, so a typo (or a renamed
      module) fails loudly instead of silently freezing the entire model and
      training nothing;
    - it logs a per-prefix count instead of dumping several thousand
      parameter names into the log.

    Runs at ``before_run``, i.e. after the optimizer has been built. Frozen
    parameters therefore still occupy (unused) param groups; they receive no
    gradient, so the optimizer and weight decay skip them. This matches
    upstream, where mmcv had the same ordering.
    """

    def __init__(self, finetune_weight):
        assert finetune_weight, 'finetune_weight must be a non-empty list'
        self.finetune_weight = list(finetune_weight)

    def before_run(self, runner):
        model = runner.model
        model = model.module if hasattr(model, 'module') else model

        matched = {prefix: 0 for prefix in self.finetune_weight}
        num_frozen, num_trained = 0, 0

        for name, param in model.named_parameters():
            prefix = next(
                (f for f in self.finetune_weight if name.startswith(f)), None)
            if prefix is None:
                param.requires_grad = False
                num_frozen += param.numel()
            else:
                matched[prefix] += param.numel()
                num_trained += param.numel()

        unmatched = [f for f, n in matched.items() if n == 0]
        assert not unmatched, (
            f'FreezeWeightHook: no parameter starts with {unmatched}. '
            'Nothing would be trained -- check the module names against '
            'model.named_parameters().')

        runner.logger.info(
            'FreezeWeightHook: training %.3fM params, froze %.3fM (%s)' % (
                num_trained / 1e6, num_frozen / 1e6,
                ', '.join(f'{f}: {n / 1e6:.3f}M' for f, n in matched.items())))
