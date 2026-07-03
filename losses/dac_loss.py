import math

import torch.nn as nn
import torch.nn.functional as F


class DACLoss(nn.Module):
    """Divergence-Aware Contrastive loss: L_DAC = L_pull + L_push.

    Pull loss softly pulls every normal snippet toward every prototype,
    weighted by its responsibility (all normal snippets, no top-k - mirrors
    BN-WVAD's own NormalLoss, which likewise penalizes every normal-video
    snippet with no selection):

        L_pull = (1/|C_norm|) * sum_i sum_k r_ik * ||z_i - mu_k||^2

    Push loss pushes abnormal snippets away from their nearest prototype.
    Snippets are selected as the top-k (by the current fused anomaly score
    S_i) within each abnormal video - the same "abnormal evidence" signal
    L_MIL uses via max(S+), generalized from k=1 to a small top-k for a
    lower-variance gradient (weak video-level labels mean not every snippet
    of an abnormal video is truly anomalous, so pushing *all* of them would
    corrupt the prototype geometry):

        L_push = (1/|C_abn|) * sum_j max(0, m - min_k ||z_j - mu_k||^2)
    """

    def __init__(self, m_push=1.0, topk_ratio=0.1):
        super().__init__()
        self.m_push = m_push
        self.topk_ratio = topk_ratio

    def forward(self, result):
        r = result["r"]  # (B,T,K)
        dist2_plain = result["dist2_plain"]  # (B,T,K)  ||z_i - mu_k||^2, ungated
        S = result["S"]  # (B,T)

        B, T, K = r.shape
        half = B // 2

        r_norm = r[:half]
        dist2_plain_norm = dist2_plain[:half]
        L_pull = (r_norm * dist2_plain_norm).sum(-1).mean()

        S_abn = S[half:]  # (B/2,T)
        dist2_plain_abn = dist2_plain[half:]  # (B/2,T,K)
        k = min(T, max(1, math.ceil(self.topk_ratio * T)))
        topk_idx = S_abn.topk(k, dim=1).indices  # (B/2,k)
        selected = dist2_plain_abn.gather(1, topk_idx.unsqueeze(-1).expand(-1, -1, K))  # (B/2,k,K)
        min_k_dist2 = selected.min(dim=-1).values  # (B/2,k)
        L_push = F.relu(self.m_push - min_k_dist2).mean()

        return L_pull + L_push, L_pull.detach(), L_push.detach()
