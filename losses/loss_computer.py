import torch.nn as nn

from .mil_loss import MILLoss
from .dac_loss import DACLoss


class LossComputer(nn.Module):
    """Stage-gated combination of the losses:

        Stage "warmup": L = L_MIL
        Stage "joint":  L = L_MIL + lambda_dac * L_DAC
    """

    def __init__(self, args):
        super().__init__()
        self.mil_loss = MILLoss(m_mil=args.m_mil)
        self.dac_loss = DACLoss(m_push=args.m_push, topk_ratio=args.dac_topk_ratio)
        self.lambda_dac = args.lambda_dac

    def forward(self, result, stage):
        loss = {}

        mil = self.mil_loss(result)
        loss["mil_loss"] = mil

        if stage == "joint":
            dac, pull, push = self.dac_loss(result)
            loss["dac_loss"] = dac
            loss["pull_loss"] = pull
            loss["push_loss"] = push
            loss["total_loss"] = mil + self.lambda_dac * dac
        else:
            loss["total_loss"] = mil

        return loss["total_loss"], loss
