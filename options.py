import argparse
import os

DATASET_CONFIG = {
    "ucf": dict(
        list_prefix="UCF",
        normal_split_idx=8100,
        normal_marker="Normal",
        ncrops=10,
        gt_file="frame_label/ucf_gt_org2.npy",
        log_seg="ucf",
        default_root_dir=os.path.join("..", "data_ucf"),
        primary_metric="AUC",
    ),
    "xd": dict(
        list_prefix="XD",
        normal_split_idx=9525,
        normal_marker="_label_A",
        ncrops=5,
        gt_file="frame_label/xd_gt.npy",
        log_seg="xd",
        default_root_dir=os.path.join("..", "data_xd"),
        primary_metric="AP",
    ),
}


def _str2bool(v):
    if isinstance(v, bool):
        return v
    return v.lower() in ("1", "true", "yes", "y", "t")


def parse_args():
    descript = "MCASD-WVAD: Multi-Prototype Statistical Modeling for Weakly-supervised Video Anomaly Detection"
    parser = argparse.ArgumentParser(description=descript)

    # --- dataset selection ---
    parser.add_argument(
        "--dataset", type=str, choices=list(DATASET_CONFIG.keys()), required=True
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default=None,
        help="feature root dir; defaults per --dataset to ../data_ucf or ../data_xd",
    )
    parser.add_argument("--list_dir", type=str, default="list")

    # --- carried over from base paper (unchanged meaning) ---
    parser.add_argument("--len_feature", type=int, default=1024)
    parser.add_argument("--log_path", type=str, default="logs/")
    parser.add_argument("--model_path", type=str, default="ckpts/")
    parser.add_argument(
        "--lr",
        type=str,
        default="[0.0001]*1000",
        help="learning rates for steps (list form); length must equal warmup_iters+joint_iters",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--num_segments", type=int, default=200)
    parser.add_argument(
        "--seed", type=int, default=2022, help="random seed (-1 for no manual seed)"
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--plot_freq", type=int, default=5)
    parser.add_argument("--weight_decay", type=float, default=0.00005)
    parser.add_argument("--version", type=str, default="train")
    parser.add_argument(
        "--ckpt", type=str, default=None, help="checkpoint path (used by infer.py)"
    )

    # --- architecture: multi-prototype statistical modeling ---
    parser.add_argument("--K", type=int, default=8, help="number of normal prototypes")
    parser.add_argument("--eps_var", type=float, default=1e-6)

    # --- architecture: adaptive gating ---
    parser.add_argument("--gating_bottleneck_ratio", type=int, default=4)
    parser.add_argument(
        "--gating_shared",
        type=_str2bool,
        default=True,
        help="True: one MLP shared across prototypes. False: one MLP per prototype.",
    )

    # --- architecture: MIL classifier ---
    parser.add_argument("--clf_hidden", type=int, default=128)

    # --- architecture: divergence estimation ---
    parser.add_argument("--window_sizes", type=int, nargs="+", default=[8, 32, 128])
    parser.add_argument(
        "--alpha", type=float, default=0.5, help="D_global vs D_local mix"
    )
    parser.add_argument("--alpha_learnable", action="store_true")
    parser.add_argument(
        "--beta",
        type=float,
        default=0.5,
        help="classifier vs divergence mix in final score",
    )
    parser.add_argument("--beta_learnable", action="store_true")

    # --- losses ---
    parser.add_argument("--lambda_dac", type=float, default=1.0)
    parser.add_argument("--m_mil", type=float, default=1.0, help="MIL ranking margin")
    parser.add_argument("--m_push", type=float, default=1.0, help="push-loss margin")
    parser.add_argument(
        "--dac_topk_ratio",
        type=float,
        default=0.1,
        help="push-loss abnormal snippet top-k ratio",
    )

    # --- prototype EMA ---
    parser.add_argument(
        "--proto_momentum", type=float, default=0.9, help="Stage-2 EMA momentum"
    )
    parser.add_argument(
        "--proto_momentum_warmup",
        type=float,
        default=0.999,
        help="Stage-1 EMA momentum, if enabled",
    )
    parser.add_argument(
        "--proto_update_in_warmup",
        action="store_true",
        help="if set, apply a very-slow EMA update during warm-up; default keeps prototypes fixed",
    )

    # --- Stage 0: K-Means prototype initialization ---
    parser.add_argument("--kmeans_passes", type=int, default=1)
    parser.add_argument("--kmeans_batch_size", type=int, default=1024)
    parser.add_argument("--skip_stage0", action="store_true")

    # --- training stage lengths ---
    parser.add_argument("--warmup_iters", type=int, default=300)
    parser.add_argument("--joint_iters", type=int, default=700)

    return init_args(parser.parse_args())


def init_args(args):
    args.dataset_cfg = DATASET_CONFIG[args.dataset]

    if args.root_dir is None:
        args.root_dir = args.dataset_cfg["default_root_dir"]

    args.lr = eval(args.lr)
    args.num_iters = len(args.lr)
    assert args.num_iters == args.warmup_iters + args.joint_iters, (
        f"len(--lr)={args.num_iters} must equal --warmup_iters + --joint_iters "
        f"({args.warmup_iters} + {args.joint_iters} = {args.warmup_iters + args.joint_iters})"
    )

    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)
    if not os.path.exists(args.log_path):
        os.makedirs(args.log_path)

    return args
