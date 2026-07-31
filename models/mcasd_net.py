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
        C = args.model_dim

        # Raw I3D features enter the network with no normalization in the base
        # paper's design. Optional here because the measured failure mode is a
        # generalization gap (the MIL objective is driven to ~0.006 while test
        # AUC caps at ~84.9, and seeds with identical loss curves spread 0.7
        # AUC), and input normalization is a standard, parameter-cheap lever for
        # exactly that -- unlike added capacity, which an already-fitting model
        # would mostly convert into overfitting.
        self.input_norm = nn.LayerNorm(input_size) if args.input_norm else None

        self.embedding = Temporal(input_size, C, dropout=args.embed_dropout)
        # NB: BN-WVAD hardcodes dropout=0 here and this was a verbatim port, so
        # the encoder has run entirely unregularized until now.
        self.selfatt = Transformer(
            C,
            args.tf_depth,
            args.tf_heads,
            args.tf_dim_head,
            C,
            dropout=args.tf_dropout,
        )
        self.prototypes = PrototypeBank(K=args.K, C=C, eps_var=args.eps_var)
        self.gating = AdaptiveGating(
            C=C, K=args.K, ratio=args.gating_bottleneck_ratio, shared=args.gating_shared
        )
        self.classifier = MILClassifier(
            C=C,
            hidden=args.clf_hidden,
            arch=args.clf_arch,
            use_sigmoid=args.clf_sigmoid,
            dropout=args.clf_dropout,
            dilation=args.clf_dilation,
        )
        self.window_sizes = args.window_sizes
        self.dlocal_loo = args.dlocal_loo
        self.dlocal_agg = args.dlocal_agg
        if args.dlocal_agg == "softmax":
            self.win_weights = nn.Parameter(torch.zeros(len(args.window_sizes)))
        else:
            self.win_weights = None

        # --- branch score normalization ---
        # C_i is bounded (sigmoid) while D_total is an unbounded log-likelihood:
        # measured on trained checkpoints, std(D)/std(C) is 10-21x (and 3e4-9e5x
        # when lambda_dac=0), so at beta=0.5 the classifier's *effective* share
        # of the fused score is ~4.5%. A bounded quantity cannot compete with an
        # unbounded one in a linear mix at any fixed beta, so the classifier is
        # gradient-starved by construction and saturates.
        #
        # "bn" standardizes each branch before fusing. At eval time BatchNorm is
        # a per-sample monotone affine map, so neither branch's own ranking (and
        # therefore neither branch's own AUC) can change -- nothing already
        # measured is put at risk. What changes is training: both branches now
        # carry comparable gradient, beta becomes meaningful, and m_mil = 1.0
        # becomes "one standard deviation of separation" rather than a margin
        # the classifier provably cannot reach on its own.
        #
        # Score normalization is also the base paper's own central mechanism
        # (BN-WVAD), so this is a documented design choice rather than a hack.
        #
        # affine=False deliberately. With a learnable scale gamma the eval-time
        # map is x -> gamma*(x-mu)/sigma + b, which is only monotone *increasing*
        # while gamma > 0; nothing constrains that, and a gamma that went
        # negative would silently invert a branch's ranking. Dropping the affine
        # makes the transform pure standardization, so monotonicity is exact
        # rather than merely likely and the "branch AUC cannot change" guarantee
        # actually holds. It also keeps beta as the single interpretable mixing
        # knob instead of splitting branch weighting between beta and two
        # redundant gammas, and adds zero parameters (running stats are buffers).
        self.score_norm = args.score_norm
        if args.score_norm == "bn":
            self.bn_c = nn.BatchNorm1d(1, affine=False)
            self.bn_d = nn.BatchNorm1d(1, affine=False)

        # alpha has been a FIXED constant (never learned) for every run this
        # project has logged: --alpha_learnable defaulted to store_true/False, so
        # trained_alpha == the --alpha CLI value on every checkpoint measured.
        # alpha_floor/alpha_ceil bound the learnable case so D_local's weight
        # (1 - alpha) can be squeezed small but never trained to exactly zero --
        # the thesis's contribution is centered on D_global AND D_local jointly,
        # so D_local staying dead weight in training (as it is when alpha=1.0,
        # measured worse in a1: 84.02 vs the 0.5-mix baseline) is the outcome to
        # avoid, not the goal, even though it scores ~60 AUC alone at inference.
        self.alpha_learnable = args.alpha_learnable
        self.alpha_floor = args.alpha_floor
        self.alpha_ceil = args.alpha_ceil
        self.beta_learnable = args.beta_learnable
        if args.alpha_learnable:
            span = args.alpha_ceil - args.alpha_floor
            p = (args.alpha - args.alpha_floor) / span
            p = min(max(p, 1e-4), 1 - 1e-4)  # keep the initial logit finite
            self.alpha_raw = nn.Parameter(_logit(p))
        else:
            self.register_buffer("alpha_raw", torch.tensor(float(args.alpha)))
        if args.beta_learnable:
            self.beta_raw = nn.Parameter(_logit(args.beta))
        else:
            self.register_buffer("beta_raw", torch.tensor(float(args.beta)))

        self.stage = "warmup"

    @property
    def alpha(self):
        if self.alpha_learnable:
            span = self.alpha_ceil - self.alpha_floor
            return self.alpha_floor + span * torch.sigmoid(self.alpha_raw)
        return self.alpha_raw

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

        if self.input_norm is not None:
            x = self.input_norm(x)
        z = self.selfatt(self.embedding(x))  # (B,T,C)

        gamma = self.gating(z, self.prototypes.mu)  # (B,T,K,C)
        d2 = self.prototypes.gated_distance(z, gamma)  # (B,T,K)
        r = self.prototypes.responsibilities(d2)  # (B,T,K)
        D_global = self.prototypes.global_divergence(d2)  # (B,T)
        g = aggregated_gate(r, gamma)  # (B,T,C)
        D_local = local_divergence(
            z,
            g,
            self.window_sizes,
            eps=self.prototypes.eps_var,
            loo=self.dlocal_loo,
            agg=self.dlocal_agg,
            win_weights=self.win_weights,
        )  # (B,T)
        D_total = combine(D_global, D_local, self.alpha)  # (B,T)
        C_i = self.classifier(z)  # (B,T)

        if self.score_norm == "bn":
            C_s = self.bn_c(C_i.unsqueeze(1)).squeeze(1)
            D_s = self.bn_d(D_total.unsqueeze(1)).squeeze(1)
        else:
            C_s, D_s = C_i, D_total
        S_i = self.beta * C_s + (1 - self.beta) * D_s  # (B,T)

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
                # post-normalization branch scores, i.e. what actually goes into
                # S_i. Identical to C/D_total when score_norm == "none".
                "C_s": C_s,
                "D_s": D_s,
                "dist2_plain": dist2_plain,
            }
        else:  # "test"
            if n > 1:
                b_ = S_i.shape[0] // n
                S_i = S_i.view(b_, n, -1).mean(1)
            return S_i
