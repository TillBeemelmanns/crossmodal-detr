# Hooks for the CMT training recipe.
from mmengine.dataset import Compose
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class GTPasteFadeHook(Hook):
    """Switch the training pipeline at ``switch_epoch``, through wrappers.

    Use this instead of ``mmdet.PipelineSwitchHook`` with ``CBGSDataset``.
    mmdet's hook sets ``runner.train_dataloader.dataset.pipeline``, which is
    the *wrapper* here. The wrapper never reads that attribute, so the hook
    logs "Switch pipeline now!" and nothing changes. This hook unwraps to the
    innermost dataset and asserts that it owns a ``pipeline``.

    ``runner.epoch`` is 0-indexed: ``switch_epoch=15`` keeps the original
    pipeline for epochs 0..14 and switches for 15..19.
    """

    def __init__(self, switch_epoch, switch_pipeline):
        self.switch_epoch = switch_epoch
        self.switch_pipeline = switch_pipeline
        self._restart_dataloader = False
        self._has_switched = False

    @staticmethod
    def _innermost(dataset):
        """Unwrap CBGSDataset / ClassBalanced / Repeat wrappers."""
        seen = 0
        while hasattr(dataset, 'dataset') and seen < 10:
            dataset = dataset.dataset
            seen += 1
        return dataset

    def before_train_epoch(self, runner):
        if self._has_switched or runner.epoch < self.switch_epoch:
            if self._restart_dataloader:
                runner.train_dataloader._DataLoader__initialized = True
            return

        train_loader = runner.train_dataloader
        target = self._innermost(train_loader.dataset)
        assert hasattr(target, 'pipeline'), (
            f'{type(target).__name__} has no `pipeline`; the GT-paste fade '
            'would silently do nothing (see this hook\'s docstring)')
        target.pipeline = Compose(self.switch_pipeline)
        runner.logger.info(
            f'GTPasteFadeHook: switched pipeline on '
            f'{type(target).__name__} at epoch {runner.epoch} '
            f'({len(self.switch_pipeline)} transforms, GT-paste dropped)')

        # persistent_workers keeps a copy of the dataset in each worker, so
        # the workers must be restarted for the new pipeline to take effect.
        if getattr(train_loader, 'persistent_workers', False) is True:
            train_loader._DataLoader__initialized = False
            train_loader._iterator = None
            self._restart_dataloader = True
        self._has_switched = True
