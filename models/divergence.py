import torch
import torch.nn.functional as F


def aggregated_gate(r, gamma):
    """g_i = sum_k r_ik * gamma_ik.

    r: (B,T,K), gamma: (B,T,K,C) -> g: (B,T,C)
    """
    return (r.unsqueeze(-1) * gamma).sum(dim=2)


def local_divergence(
    z, g, window_sizes, eps=1e-6, loo=False, agg="max", win_weights=None
):
    """D_local(z_i) = agg_{n in window_sizes} mean_c g_ic * (z_ic - zbar_nc)^2 / (s_nc^2 + eps).

    Averaged (not summed) over the C feature dimensions, matching
    PrototypeBank.global_divergence's /C rescaling, so D_local stays on the
    same O(1) scale as D_global and the classifier output C_i they are mixed
    with in S_i -- see the comment there for why this matters.

    Uses centered sliding windows (offline/acausal - the whole video is
    available at inference, so contrasting a snippet against its symmetric
    neighborhood is more discriminative than a causal-only window) with
    `replicate` boundary padding so edge snippets aren't pulled toward zero.

    Sliding-window mean/var are computed via avg_pool1d (E[z], E[z^2] ->
    var = E[z^2] - E[z]^2) rather than by materializing every window with
    `unfold`: for window size n, unfold allocates an extra (B,C,T,n) tensor,
    which for n=128 at typical batch/feature sizes is tens of GiB and was
    the direct cause of CUDA OOMs. avg_pool1d gives the identical population
    mean/variance in O(B,C,T) memory.

    The E[z^2]-E[z]^2 identity is numerically unstable in float32 when a
    window is near-constant (mean >> std) -- exactly the low-divergence
    regions this metric needs to resolve precisely -- so the pooling is done
    in float64 (these tensors are only O(B,C,T), so the extra precision is
    cheap) and cast back afterwards.

    NOTE ON D_local's MEASURED QUALITY. On the reference checkpoint this term
    scores only 54.7-63.3 AUC on its own -- barely above chance -- against 84.9
    for D_global, and dropping it entirely (alpha=1.0) beat the alpha=0.5
    default on 5 of 5 checkpoints (+0.16 to +0.49 AUC). Two candidate
    explanations were tested on real features and BOTH were refuted; they are
    recorded here so they are not re-attempted:

    1. "It divides by near-zero local variance, so static (normal) stretches
       explode." False. Over 153,820 test snippets, corr(log D_local, log s^2)
       = +0.07 and mean D_local per local-variance decile is flat
       (0.50/0.60/0.72/0.80/0.79/0.65). Only 1.4% of snippets have s^2 < 1e-4,
       and those score *below* average. Raising eps does not help.

    2. "The statistic self-cancels because snippet i is inside its own window,
       so deviating from the neighborhood also inflates s_n^2." Plausible, but
       the leave-one-out correction that removes exactly this coupling (`loo`
       below) makes D_local slightly *worse*, not better: 63.30 -> 60.94 AUC
       for agg="max" and 56.94 -> 55.41 for agg="mean", on the same features.
       Its tail also stayed tame (p99 2.57 -> 2.84), so the n-1 sample
       variance estimate is not the problem either.

    The honest current reading is that D_local is a weak feature rather than a
    miscomputed one, and alpha=1.0 is the evidence-backed setting. `loo` and
    `agg` are kept as switchable ablations (both default to the original
    behavior) because the measurements above were made on an encoder *trained*
    with plain/max, which is a proxy: training with loo=True could in principle
    differ. Treat that as untested, not as expected to work.

    `loo` removes the center snippet from both window statistics exactly:

        sum_n     = n * zbar_n
        mean_loo  = (sum_n - z_i) / (n - 1)
        ez2_loo   = (n * E[z^2]_n - z_i^2) / (n - 1)
        var_loo   = ez2_loo - mean_loo^2

    At the sequence boundaries `replicate` padding means the window contains
    duplicated edge values, so the correction removes one of several identical
    copies there; the center snippet is always a genuine member of its own
    window, so the correction stays valid, it is just a slightly weaker
    de-biasing at the two ends.

    `agg` selects how the per-window scores are combined: "max" (original),
    "mean", or "softmax" (weighted by softmax(win_weights), a learnable vector
    owned by MCASDNet). Measured: "max" beats "mean" by ~6 AUC with or without
    loo, so the original choice is the right one and "softmax" -- which spans
    both, and equals "mean" at initialization since softmax(zeros) is uniform
    -- is the only variant worth a run.

    z: (B,T,C), g: (B,T,C) -> D_local: (B,T)
    """
    z_perm = z.permute(0, 2, 1).double()  # (B,C,T)
    z2_perm = z_perm * z_perm
    per_window = []
    for n in window_sizes:
        pad_left = (n - 1) // 2
        pad_right = n // 2
        z_pad = F.pad(z_perm, (pad_left, pad_right), mode="replicate")  # (B,C,T+n-1)
        z2_pad = F.pad(z2_perm, (pad_left, pad_right), mode="replicate")
        zbar_n = F.avg_pool1d(z_pad, kernel_size=n, stride=1).permute(0, 2, 1)  # (B,T,C)
        ez2_n = F.avg_pool1d(z2_pad, kernel_size=n, stride=1).permute(0, 2, 1)  # (B,T,C)

        if loo and n > 1:
            z_d = z.double()
            zbar_n = (n * zbar_n - z_d) / (n - 1)
            ez2_n = (n * ez2_n - z_d * z_d) / (n - 1)

        s2_n = (ez2_n - zbar_n * zbar_n).clamp_min(0).float()  # population variance
        zbar_n = zbar_n.float()
        D_n = (g * (z - zbar_n) ** 2 / (s2_n + eps)).mean(-1)  # (B,T)
        per_window.append(D_n)

    stacked = torch.stack(per_window, dim=-1)  # (B,T,W)
    if agg == "max":
        return stacked.max(dim=-1).values
    if agg == "mean":
        return stacked.mean(dim=-1)
    if agg == "softmax":
        if win_weights is None:
            raise ValueError("agg='softmax' requires win_weights")
        w = torch.softmax(win_weights, dim=0).view(1, 1, -1)
        return (stacked * w).sum(dim=-1)
    raise ValueError(f"unknown dlocal_agg: {agg}")


def combine(D_global, D_local, alpha):
    """D_total = alpha*D_global + (1-alpha)*D_local. alpha: float or 0-d tensor in [0,1]."""
    return alpha * D_global + (1 - alpha) * D_local
