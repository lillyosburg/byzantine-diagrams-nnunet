from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
import torch
import numpy as np

class TrainerClassImbalance(nnUNetTrainer):

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.oversample_foreground_percent = 0.66

    def _build_loss(self):
        freq = torch.tensor([411, 297, 120, 22, 124, 224], device=self.device)
        weights = 1.0 / torch.sqrt(freq)
        weights = weights / weights.mean()
        class_weights = torch.cat([torch.ones(1, device=self.device), weights])

        if self.label_manager.has_regions:
            raise NotImplementedError(
                "Region-based training not supported in this custom trainer."
            )
        loss = DC_and_CE_loss(
            soft_dice_kwargs={
                'batch_dice': self.configuration_manager.batch_dice,
                'smooth': 1e-5,
                'do_bg': False,
                'ddp': self.is_ddp
            },
            ce_kwargs={
                'weight': class_weights
            },
            weight_dice=1,
            weight_ce=1,
            ignore_label=self.label_manager.ignore_label,
            dice_class=MemoryEfficientSoftDiceLoss
        )
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()

            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0
            weights = weights / weights.sum()

            loss = DeepSupervisionWrapper(loss, weights)

        return loss

