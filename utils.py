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
    scales during training (see PrototypeBank.global_divergence docstring)."""
    stats = {}
    for name in ("C", "D_global", "D_local", "D_total", "S"):
        t = res[name].detach()
        stats[f"scores/{name}_min"] = t.min().item()
        stats[f"scores/{name}_mean"] = t.mean().item()
        stats[f"scores/{name}_max"] = t.max().item()
    return stats
