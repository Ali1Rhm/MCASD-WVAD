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
        self.register_buffer("dead_streak", torch.zeros(K, dtype=torch.long))
        self.register_buffer("total_revivals", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def set_from_kmeans(self, mu, sigma2, pi):
        self.mu.copy_(mu)
        self.sigma2.copy_(sigma2.clamp_min(self.eps_var))
        self.pi.copy_(pi / pi.sum())
        self.dead_streak.zero_()
        self.total_revivals.zero_()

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

        Averaged rather than summed over C for the same reason as
        global_divergence: summed over C=512 raw feature dims this sits at
        O(10-100+) (empirically dist2_plain averaged ~80 on real UCF data),
        which dwarfs the pull/push margins (m_push~1.0) -- concretely, it
        made L_push identically 0 (min_k dist2 never dips below margin=1),
        so abnormal snippets were never actually pushed away from any
        prototype, while L_pull (unbounded, ~20+) drowned out L_MIL (~O(1))
        once combined via lambda_dac. Averaging over C brings both losses to
        a scale where the default margins are actually meaningful.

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
    def ema_update(
        self,
        z_norm_flat,
        r_norm_flat,
        momentum,
        momentum_pi=None,
        pi_floor=0.02,
        revive_after=40,
        revive_frac=0.1,
        revive_pi_scale=0.1,
        revive_mu_blend=0.7,
    ):
        """Batch soft-EM M-step, EMA-blended into the running buffers.

        Only called during Stage 2 ("joint"), only on the batch's normal
        snippets (flattened over batch*time), matching Stage 0's K-Means which
        is also normal-only. Inputs must already be detached.

        z_norm_flat: (M,C), r_norm_flat: (M,K)

        The pi EMA below is a rich-get-richer feedback loop: responsibilities
        are softmax(log(pi) - d2/2), so a component whose pi drifts down gets
        even less responsibility next batch, which drives pi further down,
        eventually locking it out permanently (log(pi)->-inf) regardless of
        how well its mu/sigma2 fit any data. Empirically this collapses K>=4
        runs to a single active component within a few hundred joint steps,
        and the pressure starts on the very first joint-stage batch. Reviving
        a dead component fully does NOT stop the pressure from immediately
        resuming on whichever component is now weakest -- revival only
        guarantees no permanent lock-out, it does not make pi stable.
        `revive_after`/`revive_frac` add dead-prototype revival (as in VQ-VAE
        codebook collapse): a component starved for `revive_after` consecutive
        steps is reseeded from the batch's currently worst-explained points.
        `revive_pi_scale` keeps a revived component's initial pi small (a
        fraction of a fair share) rather than an instant equal share.
        `momentum_pi` (default: same as `momentum`) lets pi move on its own,
        slower schedule than mu/sigma2 -- mu/sigma2 need to track genuine
        cluster geometry at a normal rate, but pi's rich-get-richer dynamic
        benefits from moving much more slowly (e.g. 0.98+) so responsibility
        shares can't swing sharply batch-to-batch even without a hard revival
        event.

        Empirically (diagnostic run, logging proto/pi_max, proto/pi_min,
        proto/total_revivals to wandb every eval step), every AUC crash
        observed lined up exactly with a `_revive` call -- momentum_pi and
        revive_pi_scale only slow/soften the drift, they don't stop pi from
        eventually hitting the point where a hard reseed is needed, and that
        reseed itself (mu jumping to a new location) is disruptive regardless
        of how gently its pi share is introduced afterward. `pi_floor` treats
        the actual disease instead of the symptom: it keeps every component's
        pi bounded away from 0 during the ordinary EMA blend, so none of them
        ever gets locked out of the softmax (log(pi)->-inf) in the first
        place, and a starved-but-not-hopeless component can recover through
        normal competition instead of requiring a disruptive reseed at all.
        """
        if momentum_pi is None:
            momentum_pi = momentum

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

        new_pi = momentum_pi * self.pi + (1 - momentum_pi) * pi_hat
        new_pi = new_pi.clamp_min(pi_floor)
        new_pi = new_pi / new_pi.sum().clamp_min(self.eps_var)
        self.pi.copy_(new_pi)

        # --- dead-prototype revival ---
        fair_share = z_norm_flat.shape[0] / self.K
        starved = N_k_raw < revive_frac * fair_share
        self.dead_streak.copy_(
            torch.where(starved, self.dead_streak + 1, torch.zeros_like(self.dead_streak))
        )
        to_revive = (self.dead_streak >= revive_after).nonzero(as_tuple=True)[0]
        if to_revive.numel() > 0:
            self._revive(to_revive, z_norm_flat, revive_pi_scale, revive_mu_blend)

    @torch.no_grad()
    def _revive(self, dead_idx, z_norm_flat, revive_pi_scale, revive_mu_blend):
        """Reseed starved prototypes from the points worst-explained by the
        surviving (non-dead) prototypes, giving each a fresh mu/sigma2 and a
        small initial pi toehold instead of leaving it permanently locked out
        at pi≈0.

        `revive_mu_blend` moves mu only partway toward the target point
        (new_mu = revive_mu_blend*old_mu + (1-revive_mu_blend)*target) instead
        of an instant full jump. A diagnostic run with proto/* wandb logging
        showed every AUC crash lined up exactly with a _revive call even after
        pi was already dampened -- the mu jump itself (not the pi share) is
        what discontinuously reshapes gating/distance computations for a
        region of feature space in one step. A dead-but-starving component
        may need a couple of revival events (revive_after steps apart) to
        fully relocate instead of one, trading a slower rescue for a much
        smaller per-event shock."""
        healthy = torch.ones(self.K, dtype=torch.bool, device=self.mu.device)
        healthy[dead_idx] = False
        if not healthy.any():
            return  # everything starved this step; nothing to reseed from

        healthy_mu = self.mu[healthy]  # (K_h,C)
        d2_to_healthy = (
            (z_norm_flat.unsqueeze(1) - healthy_mu.unsqueeze(0)) ** 2
        ).sum(-1)  # (M,K_h)
        min_d2, _ = d2_to_healthy.min(dim=1)  # (M,)
        order = torch.argsort(min_d2, descending=True)

        avg_sigma2 = self.sigma2[healthy].mean(dim=0)
        avg_pi = self.pi[healthy].mean()
        seed_pi = revive_pi_scale * avg_pi

        for i, k in enumerate(dead_idx.tolist()):
            pick = order[i % order.numel()]
            target = z_norm_flat[pick]
            self.mu[k].copy_(revive_mu_blend * self.mu[k] + (1 - revive_mu_blend) * target)
            self.sigma2[k].copy_(avg_sigma2)
            self.pi[k].fill_(seed_pi)
            self.dead_streak[k] = 0

        self.pi.copy_(self.pi / self.pi.sum().clamp_min(self.eps_var))
        self.total_revivals += dead_idx.numel()
