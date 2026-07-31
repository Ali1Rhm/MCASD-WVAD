import math

import torch.nn as nn
import torch.nn.functional as F


class MILLoss(nn.Module):
    """Weakly-supervised MIL ranking loss:

        L_MIL = max(0, m_MIL - mean(top-k S+) + mean(top-k S-))

    S+ = scores from abnormal-bag videos, S- = scores from normal-bag videos.
    The dataloader always yields batches as [normal_half, abnormal_half]
    (see dataset_loader.py / train.py), so this generalizes the single-pair
    formula to the loader's natural B/2 normal + B/2 abnormal pairing,
    averaging the hinge over all paired items.

    `topk_ratio` sets k = ceil(topk_ratio * T), clamped to >= 1. The original
    formulation is k = 1 (plain max), which is what topk_ratio <= 0 selects --
    and note that topk(1).values.mean(1) is exactly max(dim=1).values, so the
    default path is numerically identical to the original, not merely close.

    Why k > 1 matters here: with k = 1 this objective constrains exactly two
    numbers per video pair out of 2*T, so at batch_size=64 / num_segments=200
    it derives gradient from 64 of 12,800 snippets (0.5%). Measured on the
    reference runs, the hinge falls to ~0.006 by step 800 -- the model has
    fully solved "make the single most anomalous snippet outrank the single
    highest normal snippet" and has no remaining incentive to order the other
    199, which is precisely what frame-level AUC scores. Averaging over a
    top-k set forces a *set* of snippets to be elevated instead of one spike;
    this is the same move RTFM/MGFN/S3R make.
    """

    def __init__(self, m_mil=1.0, topk_ratio=0.0):
        super().__init__()
        self.m_mil = m_mil
        self.topk_ratio = topk_ratio

    def forward(self, result):
        S = result["S"]  # (B,T)
        half = S.shape[0] // 2
        S_norm = S[:half]
        S_abn = S[half:]
        T = S.shape[1]

        k = 1 if self.topk_ratio <= 0 else min(T, max(1, math.ceil(self.topk_ratio * T)))

        S_plus = S_abn.topk(k, dim=1).values.mean(dim=1)  # (B/2,)
        S_minus = S_norm.topk(k, dim=1).values.mean(dim=1)  # (B/2,)

        return F.relu(self.m_mil - S_plus + S_minus).mean()
