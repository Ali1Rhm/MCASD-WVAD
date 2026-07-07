import torch
import torch.nn as nn


class PrototypeBank(nn.Module):
    """Multi-Prototype Statistical Modeling.

    Maintains K diagonal-Gaussian "normal" prototypes (mean mu, variance sigma2,
    prior pi). These are statistics, not learned weights: they are set once by
    Mini-Batch K-Means (Stage 0, see stage0_init_prototypes.py) and thereafter
    updated by an Exponential Moving Average of batch soft-assignment statistics
    (Stage 2 only, see ema_update). They are registered as buffers so the
    optimizer never touches them directly.
    """

    def __init__(self, K, C, eps_var=1e-6):
        super().__init__()
        self.K = K
        self.C = C
        self.eps_var = eps_var

        self.register_buffer("mu", torch.zeros(K, C))
        self.register_buffer("sigma2", torch.ones(K, C))
        self.register_buffer("pi", torch.full((K,), 1.0 / K))

    @torch.no_grad()
    def set_from_kmeans(self, mu, sigma2, pi):
        self.mu.copy_(mu)
        self.sigma2.copy_(sigma2.clamp_min(self.eps_var))
        self.pi.copy_(pi / pi.sum())

    def gated_distance(self, z, gamma):
        """Gated diagonal Mahalanobis distance, d_ik^2.

        z: (B,T,C), gamma: (B,T,K,C) -> d2: (B,T,K)
        """
        resid2 = (z.unsqueeze(2) - self.mu.view(1, 1, self.K, self.C)) ** 2
        d2 = (
            gamma * resid2 / (self.sigma2.view(1, 1, self.K, self.C) + self.eps_var)
        ).sum(-1)
        return d2

    def plain_sqdist(self, z):
        """Mean-per-dimension squared Euclidean distance ||z_i - mu_k||^2 / C,
        used by the pull/push losses (DACLoss).

        z: (B,T,C) -> (B,T,K)
        """
        resid2 = (z.unsqueeze(2) - self.mu.view(1, 1, self.K, self.C)) ** 2
        return resid2.mean(-1)

    def responsibilities(self, d2):
        """Soft assignment r_ik = pi_k*exp(-d_ik^2/2) / sum_j pi_j*exp(-d_ij^2/2).

        Implemented as a numerically stable softmax over log(pi) - d2/2.
        d2: (B,T,K) -> r: (B,T,K)
        """
        log_pi = torch.log(self.pi.clamp_min(self.eps_var))
        log_w = log_pi.view(1, 1, self.K) - 0.5 * d2
        return torch.softmax(log_w, dim=-1)

    def global_divergence(self, d2):
        """D_global = -log P(z_i) / C, P(z_i) = sum_k pi_k*exp(-d_ik^2/2).

        d2 sums a per-dimension chi-squared-like term over C feature
        dimensions, so raw -log P(z_i) scales with C (empirically ~O(100)
        for C=512) while the MIL classifier's C_i in in [0,1] -- mixing them
        via S_i = beta*C_i + (1-beta)*D_total then makes D_total dominate
        S_i almost completely regardless of beta, and the MIL margin
        (~O(1)) becomes meaningless at that scale. Dividing by C rescales
        this to a per-dimension average divergence (~O(1) for a well-fit
        Gaussian, by chi-squared expectation), which is comparable to C_i.
        This is a monotonic per-sample rescaling: it does not change the
        internal ranking self-divergence induces, only how it composes with
        C_i. `responsibilities()` and Stage-0/EMA prototype fitting still use
        the unscaled d2 directly, so soft-assignment/GMM semantics are
        unaffected.

        d2: (B,T,K) -> D_global: (B,T)
        """
        log_pi = torch.log(self.pi.clamp_min(self.eps_var))
        log_w = log_pi.view(1, 1, self.K) - 0.5 * d2
        return -torch.logsumexp(log_w, dim=-1) / self.C

    @torch.no_grad()
    def ema_update(self, z_norm_flat, r_norm_flat, momentum):
        """Batch soft-EM M-step, EMA-blended into the running buffers.

        Only called during Stage 2 ("joint"), only on the batch's normal
        snippets (flattened over batch*time), matching Stage 0's K-Means which
        is also normal-only. Inputs must already be detached.

        z_norm_flat: (M,C), r_norm_flat: (M,K)
        """
        N_k_raw = r_norm_flat.sum(0)  # (K,)
        N_k = N_k_raw + self.eps_var

        mu_hat = (r_norm_flat.t() @ z_norm_flat) / N_k.unsqueeze(-1)  # (K,C)
        resid2 = (z_norm_flat.unsqueeze(1) - mu_hat.unsqueeze(0)) ** 2  # (M,K,C)
        sigma2_hat = (r_norm_flat.unsqueeze(-1) * resid2).sum(0) / N_k.unsqueeze(
            -1
        )  # (K,C)
        pi_hat = N_k_raw / N_k_raw.sum().clamp_min(self.eps_var)

        # Guard against near-zero-responsibility prototypes this batch: leave
        # them unchanged rather than blending in a degenerate estimate.
        active = (N_k_raw > 1e-3).view(self.K, 1)

        new_mu = momentum * self.mu + (1 - momentum) * mu_hat
        new_sigma2 = momentum * self.sigma2 + (1 - momentum) * sigma2_hat
        self.mu.copy_(torch.where(active, new_mu, self.mu))
        self.sigma2.copy_(
            torch.where(active, new_sigma2, self.sigma2).clamp_min(self.eps_var)
        )

        new_pi = momentum * self.pi + (1 - momentum) * pi_hat
        new_pi = new_pi / new_pi.sum().clamp_min(self.eps_var)
        self.pi.copy_(new_pi)
