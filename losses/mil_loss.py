import torch.nn as nn
import torch.nn.functional as F


class MILLoss(nn.Module):
    """Standard weakly-supervised MIL ranking loss:

        L_MIL = max(0, m_MIL - max(S+) + max(S-))

    S+ = scores from abnormal-bag videos, S- = scores from normal-bag videos.
    The dataloader always yields batches as [normal_half, abnormal_half]
    (see dataset_loader.py / train.py), so this generalizes the single-pair
    formula to the loader's natural B/2 normal + B/2 abnormal pairing,
    averaging the hinge over all paired items.
    """

    def __init__(self, m_mil=1.0):
        super().__init__()
        self.m_mil = m_mil

    def forward(self, result):
        S = result["S"]  # (B,T)
        half = S.shape[0] // 2
        S_norm = S[:half]
        S_abn = S[half:]

        S_plus = S_abn.max(dim=1).values  # (B/2,)
        S_minus = S_norm.max(dim=1).values  # (B/2,)

        return F.relu(self.m_mil - S_plus + S_minus).mean()
