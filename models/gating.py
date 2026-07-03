import torch
import torch.nn as nn


class AdaptiveGating(nn.Module):
    """Prototype-Specific Adaptive Gating.

    gamma_ik = sigmoid(MLP(z_i - mu_k)) in [0,1]^C

    By default a single MLP is shared across all K prototypes: it is applied
    to each per-prototype residual (z_i - mu_k) independently, so the gate can
    still specialize per prototype through its input while keeping the
    parameter count independent of K (K then stays a free ablation knob).
    Pass shared=False to instead give every prototype its own MLP copy.
    """

    def __init__(self, C, K, ratio=4, shared=True):
        super().__init__()
        self.C = C
        self.K = K
        self.shared = shared
        hidden = max(1, C // ratio)

        def make_mlp():
            return nn.Sequential(
                nn.Linear(C, hidden),
                nn.ReLU(),
                nn.Linear(hidden, C),
                nn.Sigmoid(),
            )

        if shared:
            self.mlp = make_mlp()
        else:
            self.mlps = nn.ModuleList([make_mlp() for _ in range(K)])

    def forward(self, z, mu):
        """z: (B,T,C), mu: (K,C) -> gamma: (B,T,K,C)"""
        B, T, C = z.shape
        resid = z.unsqueeze(2) - mu.view(1, 1, self.K, C)  # (B,T,K,C)

        if self.shared:
            flat = resid.reshape(B * T * self.K, C)
            gamma = self.mlp(flat).view(B, T, self.K, C)
        else:
            outs = [self.mlps[k](resid[:, :, k, :]) for k in range(self.K)]
            gamma = torch.stack(outs, dim=2)  # (B,T,K,C)

        return gamma
