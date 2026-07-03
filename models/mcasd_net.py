import torch
import torch.nn as nn
from torch.nn.modules.module import Module

from .embedding import Temporal
from .translayer import Transformer
from .prototypes import PrototypeBank
from .gating import AdaptiveGating
from .classifier import MILClassifier
from .divergence import aggregated_gate, local_divergence, combine


def _logit(p):
    p = float(p)
    return torch.log(torch.tensor(p / (1.0 - p)))


class MCASDNet(Module):
    """Top-level network implementing introduced framework:
    Feature Extraction -> {Multi-Prototype Statistical Modeling +
    Prototype-Specific Adaptive Gating -> Statistical Divergence Estimation}
    and, in parallel, the MIL Classifier -> Final Anomaly Score.

    `self.stage` controls forward()'s behavior, analogous to BN-WVAD's
    `net.flag`:
      - "warmup": full dict output, used with L_MIL only (Stage 1).
      - "joint":  full dict output, used with L_MIL + lambda*L_DAC (Stage 2).
      - "test":   returns only the final score S_i, crop-averaged if the
                  input carries a crop dimension (Stage 3 / inference).
    Stage 0 (prototype K-Means init) does not go through this flag; it is
    driven externally by stage0_init_prototypes.py while embedding/selfatt
    are frozen.
    """

    def __init__(self, input_size, args):
        super().__init__()
        self.args = args
        self.K = args.K
        C = 512

        self.embedding = Temporal(input_size, C)
        self.selfatt = Transformer(C, 2, 4, 128, C, dropout=0)
        self.prototypes = PrototypeBank(K=args.K, C=C, eps_var=args.eps_var)
        self.gating = AdaptiveGating(
            C=C, K=args.K, ratio=args.gating_bottleneck_ratio, shared=args.gating_shared
        )
        self.classifier = MILClassifier(C=C, hidden=args.clf_hidden)
        self.window_sizes = args.window_sizes

        self.alpha_learnable = args.alpha_learnable
        self.beta_learnable = args.beta_learnable
        if args.alpha_learnable:
            self.alpha_raw = nn.Parameter(_logit(args.alpha))
        else:
            self.register_buffer("alpha_raw", torch.tensor(float(args.alpha)))
        if args.beta_learnable:
            self.beta_raw = nn.Parameter(_logit(args.beta))
        else:
            self.register_buffer("beta_raw", torch.tensor(float(args.beta)))

        self.stage = "warmup"

    @property
    def alpha(self):
        return torch.sigmoid(self.alpha_raw) if self.alpha_learnable else self.alpha_raw

    @property
    def beta(self):
        return torch.sigmoid(self.beta_raw) if self.beta_learnable else self.beta_raw

    def forward(self, x):
        if x.dim() == 4:  # crop-concatenated test input (B,ncrops,T,D)
            b, n, t, d = x.shape
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.shape
            n = 1

        z = self.selfatt(self.embedding(x))  # (B,T,C)

        gamma = self.gating(z, self.prototypes.mu)  # (B,T,K,C)
        d2 = self.prototypes.gated_distance(z, gamma)  # (B,T,K)
        r = self.prototypes.responsibilities(d2)  # (B,T,K)
        D_global = self.prototypes.global_divergence(d2)  # (B,T)
        g = aggregated_gate(r, gamma)  # (B,T,C)
        D_local = local_divergence(
            z, g, self.window_sizes, eps=self.prototypes.eps_var
        )  # (B,T)
        D_total = combine(D_global, D_local, self.alpha)  # (B,T)
        C_i = self.classifier(z)  # (B,T)
        S_i = self.beta * C_i + (1 - self.beta) * D_total  # (B,T)

        if self.stage in ("warmup", "joint"):
            dist2_plain = self.prototypes.plain_sqdist(z)  # (B,T,K)
            return {
                "z": z,
                "r": r,
                "S": S_i,
                "C": C_i,
                "D_total": D_total,
                "D_global": D_global,
                "D_local": D_local,
                "dist2_plain": dist2_plain,
            }
        else:  # "test"
            if n > 1:
                b_ = S_i.shape[0] // n
                S_i = S_i.view(b_, n, -1).mean(1)
            return S_i
