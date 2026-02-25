from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from batchgenerators.transforms.abstract_transforms import AbstractTransform
from batchgenerators.transforms.spatial_transforms import SpatialTransform
from batchgenerators.transforms.color_transforms import BrightnessMultiplicativeTransform
import numpy as np
import torchvision
import time
import torch
from torch import nn
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


class PretrainingTrainer(nnUNetTrainer):

    def initialize(self):
        if not self.was_initialized:
            super().initialize()
            self.num_epochs = 100
            self.loss = PretrainingLoss({'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False},{'k': 10})
            if self.enable_deep_supervision:
                deep_supervision_scales = self._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
                if self.is_ddp and not self._do_i_compile():
                    weights[-1] = 1e-6
                else:
                    weights[-1] = 0

                weights = weights / weights.sum()
                self.loss = DeepSupervisionWrapper(self.loss, weights)
    
class PretrainingLoss(nn.Module):
    def __init__(self):
        super(PretrainingLoss, self).__init__()
        self.mse = nn.MSELoss()
        
    def forward(self, net_output, target):
        net_output[target == 255] = 1
        
        res = self.mse(net_output, target / 255)
        
        return res
        