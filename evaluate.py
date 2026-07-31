"""Re-score a saved checkpoint at arbitrary fusion settings, without retraining.

Motivated by the branch-isolation result: the two score heads read the same
encoder output z and are 0.91-0.97 correlated, D_local scores ~60 AUC (near
chance) on every checkpoint measured, and dropping it at test time moves x3
from 84.66 to 84.95 -- a change worth having but not worth 1.4 h of GPU to
re-derive. main.py has no eval-only path, so this provides one.

    python evaluate.py --dataset ucf --ckpt <path.pkl>
    python evaluate.py --dataset ucf --ckpt <path.pkl> --beta 0.5 --alpha 1.0
    python evaluate.py --dataset ucf --ckpt <path.pkl> --grid

--grid sweeps beta at alpha=1.0 and reports branch correlations. NOTE that
picking beta off that grid is selection on the test set and is not a reportable
number; the defensible setting is the trained beta with alpha=1.0, since
dropping D_local is justified independently by its near-chance AUC across
checkpoints rather than fitted here.

Any flag that changed the *architecture* of the checkpoint (--model_dim,
--tf_depth, --tf_heads, --tf_dim_head, --clf_arch, --clf_hidden, --K,
--input_norm, --embed_dropout, --score_norm) must be passed exactly as it was
at training time, or the strict=True load will fail loudly rather than
silently mis-loading.
"""

import argparse
import numpy as np
import torch
import torch.utils.data as tud

from options import parse_args, DATASET_CONFIG
from models.mcasd_net import MCASDNet
from dataset_loader import VideoDataset
from test import get_predicts, get_metrics


def _override(net, beta, alpha):
    """Pin beta/alpha to literal values, replacing Parameter or buffer alike.

    beta_learnable/alpha_learnable are cleared so the properties return the raw
    value verbatim instead of pushing it through a sigmoid.
    """
    net.beta_learnable = False
    net.alpha_learnable = False
    for name, val in (("beta_raw", beta), ("alpha_raw", alpha)):
        if name in net._parameters:
            del net._parameters[name]
        elif name in net._buffers:
            del net._buffers[name]
        net.register_buffer(name, torch.tensor(float(val)).cuda())
    net.stage = "test"
    net.eval()


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--ckpt", type=str, required=True)
    pre.add_argument("--grid", action="store_true")
    known, rest = pre.parse_known_args()

    import sys

    sys.argv = [sys.argv[0]] + rest
    args = parse_args()
    cfg = DATASET_CONFIG[args.dataset]

    gt = np.load(cfg["gt_file"])
    ds = VideoDataset(
        args.dataset, args.root_dir, "Test", args.num_segments, args.len_feature
    )
    loader = tud.DataLoader(ds, batch_size=cfg["ncrops"], shuffle=False, num_workers=0)

    net = MCASDNet(args.len_feature, args).cuda()
    net.load_state_dict(torch.load(known.ckpt), strict=True)

    trained_beta = float(
        torch.sigmoid(net.beta_raw.detach()) if net.beta_learnable else net.beta_raw
    )
    trained_alpha = float(
        torch.sigmoid(net.alpha_raw.detach()) if net.alpha_learnable else net.alpha_raw
    )

    def ev(beta, alpha):
        _override(net, beta, alpha)
        with torch.no_grad():
            p = get_predicts(loader, net, cfg)
        n = min(len(p), len(gt))
        m = get_metrics(p[:n], gt[:n])
        return m["AUC"] * 100, m["AP"] * 100, p[:n]

    print(f"checkpoint: {known.ckpt}")
    print(f"trained with beta={trained_beta:.3f}  alpha={trained_alpha:.3f}")
    print()

    if known.grid:
        print(f"{'beta':>5s} {'alpha':>6s} {'AUC':>7s} {'AP':>7s}   note")
        for beta, alpha, note in [
            (trained_beta, trained_alpha, "AS TRAINED"),
            (1.0, trained_alpha, "classifier only"),
            (0.0, trained_alpha, "divergence only"),
            (0.0, 1.0, "D_global only"),
            (0.0, 0.0, "D_local only  (near chance on every ckpt so far)"),
            (trained_beta, 1.0, "AS TRAINED, D_local dropped  <- defensible"),
        ]:
            a, p, _ = ev(beta, alpha)
            print(f"{beta:5.2f} {alpha:6.2f} {a:7.2f} {p:7.2f}   {note}")
        print()
        print("  beta sweep at alpha=1.0 (test-set selection -- diagnostic only):")
        for beta in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
            a, p, _ = ev(beta, 1.0)
            print(f"  {beta:5.2f} {1.0:6.2f} {a:7.2f} {p:7.2f}")
        _, _, pc = ev(1.0, 1.0)
        _, _, pd = ev(0.0, 1.0)
        _, _, pl = ev(0.0, 0.0)
        print()
        print(f"  corr(classifier, D_global) = {np.corrcoef(pc, pd)[0, 1]:+.3f}")
        print(f"  corr(classifier, D_local)  = {np.corrcoef(pc, pl)[0, 1]:+.3f}")
        print("  Fusion gain scales inversely with this: x3 corr .914 -> +0.18 over")
        print("  its best single branch, a3 corr .973 -> +0.03. Decorrelating the")
        print("  two heads is therefore the lever with a measured mechanism.")
    else:
        beta = args.beta if args.beta is not None else trained_beta
        alpha = args.alpha if args.alpha is not None else trained_alpha
        a, p, _ = ev(beta, alpha)
        print(f"beta={beta:.3f}  alpha={alpha:.3f}  ->  AUC {a:.2f}   AP {p:.2f}")


if __name__ == "__main__":
    main()
