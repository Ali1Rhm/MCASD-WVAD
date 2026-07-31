"""Tiny synthetic end-to-end smoke test for MCASDNet: shapes, gradient wiring,
EMA updates, crop-averaged test-mode output, and the Stage-0 K-Means driver.
No disk I/O, no real dataset needed. Run before any real training.
"""

import math
import types

import torch

import stage0_init_prototypes
from losses import LossComputer
from models import MCASDNet

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
assert (
    device == "cuda"
), "translayer.py's Attention hardcodes .cuda() (matches base paper) - run on a CUDA device"


def make_args():
    return types.SimpleNamespace(
        K=3,
        eps_var=1e-6,
        gating_bottleneck_ratio=4,
        gating_shared=True,
        clf_hidden=16,
        window_sizes=[2, 4, 8],
        alpha=0.5,
        alpha_learnable=False,
        beta=0.5,
        beta_learnable=False,
        m_mil=1.0,
        m_push=1.0,
        dac_topk_ratio=0.2,
        lambda_dac=1.0,
        proto_momentum=0.9,
        kmeans_batch_size=64,
    )


def check_shapes_and_grad():
    args = make_args()
    B, T, D = 8, 50, 1024
    net = MCASDNet(D, args).to(device)

    with torch.no_grad():
        net.prototypes.mu.copy_(torch.randn(args.K, 512, device=device))
        net.prototypes.sigma2.copy_(torch.ones(args.K, 512, device=device))
        net.prototypes.pi.copy_(torch.full((args.K,), 1.0 / args.K, device=device))

    criterion = LossComputer(args)
    x = torch.randn(B, T, D, device=device)

    for stage in ("warmup", "joint"):
        net.stage = stage
        result = net(x)

        assert result["S"].shape == (B, T)
        assert result["r"].shape == (B, T, args.K)
        assert result["dist2_plain"].shape == (B, T, args.K)
        assert torch.allclose(
            result["r"].sum(-1), torch.ones(B, T, device=device), atol=1e-4
        )
        assert (result["dist2_plain"] >= 0).all()
        for key in ("D_total", "D_global", "D_local"):
            assert torch.isfinite(result[key]).all(), key
            assert (result[key] >= -1e-4).all(), key  # allow tiny fp noise around 0

        total, loss_dict = criterion(result, stage=stage)
        assert torch.isfinite(total)
        assert total.requires_grad

        net.zero_grad()
        total.backward()

        for name, p in net.named_parameters():
            assert p.grad is not None, f"no grad reached {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad at {name}"

        assert (
            net.prototypes.mu.grad is None
        ), "prototype buffers must not receive gradients"
        assert net.prototypes.sigma2.grad is None
        assert net.prototypes.pi.grad is None

        print(f"[{stage}] loss={total.item():.4f} keys={list(loss_dict.keys())} OK")

    return net, args


def check_ema_update(net, args):
    M = 200
    z = torch.randn(M, 512, device=device)
    r = torch.softmax(torch.randn(M, args.K, device=device), dim=-1)

    mu_before = net.prototypes.mu.clone()
    net.prototypes.ema_update(z, r, momentum=args.proto_momentum)

    assert torch.isfinite(net.prototypes.mu).all()
    assert torch.isfinite(net.prototypes.sigma2).all()
    assert (net.prototypes.sigma2 > 0).all()
    assert torch.isfinite(net.prototypes.pi).all()
    assert abs(net.prototypes.pi.sum().item() - 1.0) < 1e-4
    assert not torch.allclose(mu_before, net.prototypes.mu)
    print("[ema_update] OK")


def check_test_mode_crop_average(net):
    net.stage = "test"
    B, ncrops, T, D = 2, 5, 50, 1024
    x4 = torch.randn(B, ncrops, T, D, device=device)
    with torch.no_grad():
        out = net(x4)
    assert out.shape == (B, T), out.shape
    print("[test crop-average] OK", out.shape)


def check_stage0():
    args = make_args()
    net = MCASDNet(1024, args).to(device)
    net.eval()

    class TinyDS(torch.utils.data.Dataset):
        def __len__(self):
            return 12

        def __getitem__(self, idx):
            return torch.randn(50, 1024), 0

    loader = torch.utils.data.DataLoader(TinyDS(), batch_size=4)
    args.kmeans_passes = 1
    stage0_init_prototypes.run(net, loader, args, device=device)

    assert torch.isfinite(net.prototypes.mu).all()
    assert torch.isfinite(net.prototypes.sigma2).all()
    assert (net.prototypes.sigma2 > 0).all()
    assert abs(net.prototypes.pi.sum().item() - 1.0) < 1e-4
    print("[stage0 kmeans_init] OK")


if __name__ == "__main__":
    net, args = check_shapes_and_grad()
    check_ema_update(net, args)
    check_test_mode_crop_average(net)
    check_stage0()
    print("\nAll sanity checks passed.")
