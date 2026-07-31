import torch
import numpy as np
import random
import os

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True

def save_best_record(test_info, file_path):
    fo = open(file_path, "w")
    fo.write("Step: {}\n".format(test_info["step"][-1]))
    fo.write("AUC: {:.4f}\n".format(test_info["AUC"][-1]))
    fo.write("AP: {:.4f}\n".format(test_info["AP"][-1]))


def score_component_stats(res):
    """min/mean/max of the raw score components (C, D_global, D_local,
    D_total, S) from a forward-pass result dict, for watching whether the two
    branches mixed in S_i = beta*C_i + (1-beta)*D_total stay on comparable
    scales during training (see PrototypeBank.global_divergence docstring).

    C_s/D_s are the post-normalization branch scores actually fused into S_i;
    their std ratio is the direct read-out of whether the two branches carry
    comparable gradient (~1.0 means yes; the unnormalized default sits at
    10-21x, i.e. the classifier gets ~4.5% of the score). They are absent from
    older result dicts, hence the membership check."""
    stats = {}
    for name in ("C", "D_global", "D_local", "D_total", "S", "C_s", "D_s"):
        if name not in res:
            continue
        t = res[name].detach()
        stats[f"scores/{name}_min"] = t.min().item()
        stats[f"scores/{name}_mean"] = t.mean().item()
        stats[f"scores/{name}_max"] = t.max().item()
        stats[f"scores/{name}_std"] = t.std().item()
    if "C_s" in res and "D_s" in res:
        stats["scores/std_ratio_D_over_C"] = (
            res["D_s"].detach().std() / res["C_s"].detach().std().clamp_min(1e-12)
        ).item()
    return stats
