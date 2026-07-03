import torch
import torch.nn.functional as F


def aggregated_gate(r, gamma):
    """g_i = sum_k r_ik * gamma_ik.

    r: (B,T,K), gamma: (B,T,K,C) -> g: (B,T,C)
    """
    return (r.unsqueeze(-1) * gamma).sum(dim=2)


def local_divergence(z, g, window_sizes, eps=1e-6):
    """D_local(z_i) = max_{n in window_sizes} mean_c g_ic * (z_ic - zbar_nc)^2 / (s_nc^2 + eps).

    Averaged (not summed) over the C feature dimensions, matching
    PrototypeBank.global_divergence's /C rescaling, so D_local stays on the
    same O(1) scale as D_global and the bounded classifier output C_i they
    are mixed with in S_i -- see the comment there for why this matters.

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
        s2_n = (ez2_n - zbar_n * zbar_n).clamp_min(0).float()  # population variance
        zbar_n = zbar_n.float()
        D_n = (g * (z - zbar_n) ** 2 / (s2_n + eps)).mean(-1)  # (B,T)
        per_window.append(D_n)

    return torch.stack(per_window, dim=-1).max(dim=-1).values


def combine(D_global, D_local, alpha):
    """D_total = alpha*D_global + (1-alpha)*D_local. alpha: float or 0-d tensor in [0,1]."""
    return alpha * D_global + (1 - alpha) * D_local
