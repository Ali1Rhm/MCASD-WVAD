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
        "--wandb_mode",
        type=str,
        default="offline",
        choices=["offline", "online", "disabled"],
        help="wandb logging mode. offline (default) needs no API key and writes "
        "wandb/offline-run-*/ locally, which the analysis tooling reads.",
    )
    parser.add_argument(
        "--ckpt", type=str, default=None, help="checkpoint path (used by infer.py)"
    )

    # --- architecture: encoder capacity and regularization ---
    # All defaults reproduce the verbatim BN-WVAD port (512 / depth 2 / 4 heads /
    # dim_head 128 / dropout 0 / no input norm).
    #
    # Priority note: the measured failure mode is a GENERALIZATION gap, not
    # underfitting -- the MIL objective reaches ~0.006 while test AUC caps near
    # 84.9 across 13 runs, and seeds with near-identical loss curves spread 0.7
    # AUC. A model that already satisfies its objective converts extra capacity
    # into overfitting, so --tf_dropout / --embed_dropout / --input_norm (and the
    # dense loss terms) should be exhausted BEFORE --tf_depth / --model_dim.
    # Capacity only becomes the binding constraint once the loss stops reaching
    # ~0, which is the signal to watch for in wandb before raising it.
    parser.add_argument(
        "--tf_dropout",
        type=float,
        default=0.0,
        help="dropout inside the Transformer (attention out-projection and both "
        "FeedForward layers). BN-WVAD hardcodes 0 and this was a verbatim port, "
        "so the encoder has trained fully unregularized on 16,100 samples; this "
        "is the cheapest untried lever against the generalization gap.",
    )
    parser.add_argument(
        "--embed_dropout",
        type=float,
        default=0.0,
        help="dropout after the input Conv1d+ReLU embedding. 0 = original.",
    )
    parser.add_argument(
        "--input_norm",
        type=_str2bool,
        default=False,
        help="LayerNorm the raw per-snippet input features before the embedding. "
        "False = original (raw I3D goes straight into the Conv1d).",
    )
    parser.add_argument(
        "--model_dim", type=int, default=512, help="encoder/working channel dim C"
    )
    parser.add_argument("--tf_depth", type=int, default=2, help="Transformer blocks")
    parser.add_argument("--tf_heads", type=int, default=4, help="attention heads")
    parser.add_argument("--tf_dim_head", type=int, default=128, help="dim per head")

    # --- architecture: multi-prototype statistical modeling ---
    parser.add_argument("--K", type=int, default=4, help="number of normal prototypes")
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
    parser.add_argument(
        "--clf_arch",
        type=str,
        default="shallow",
        choices=["shallow", "deep"],
        help="'shallow' (default) is the original Conv-ReLU-Conv head: "
        "receptive field 5 snippets, no normalization, no regularization. "
        "'deep' keeps a comparable parameter count but adds GroupNorm, GELU, "
        "dropout and a dilated middle conv (receptive field 3 + 2*--clf_dilation, "
        "7 at the dilation=2 default; corrected from an earlier '9' here that "
        "mis-added the first layer's contribution).",
    )
    parser.add_argument(
        "--clf_dilation",
        type=int,
        default=2,
        help="dilation of --clf_arch deep's middle conv, i.e. its receptive "
        "field lever (RF = 3 + 2*dilation). MEASURED: this is the axis that "
        "actually worked -- shallow (RF 5) -> deep default (RF 7) was the one "
        "change this project found that helped (+0.4-0.6 AUC standalone, and "
        "d4's fused 85.28 was the first run to beat the baseline in 6 tries). "
        "Widening --clf_hidden instead (128->256, same RF) made things WORSE "
        "(d4b_deeper: 84.48 vs d4's 3-seed mean 85.19+-0.07) -- so extend RF via "
        "this flag, not via hidden width.",
    )
    parser.add_argument(
        "--clf_sigmoid",
        type=_str2bool,
        default=True,
        help="True (default, original): classifier emits a bounded score in "
        "(0,1). This caps its contribution to the MIL margin at beta*1.0 ~ 0.5 "
        "against m_mil=1.0, so the branch can never satisfy its own loss and is "
        "driven to saturation instead (measured: C = 1.0000 +/- 0.0002 across "
        "the test set when lambda_dac=0). Set False to emit a raw logit and let "
        "--score_norm put the branches on a common scale instead.",
    )
    parser.add_argument(
        "--clf_dropout", type=float, default=0.3, help="dropout for --clf_arch deep"
    )
    parser.add_argument(
        "--score_norm",
        type=str,
        default="none",
        choices=["none", "bn"],
        help="normalization applied to each branch score before fusing into "
        "S_i. 'none' (default) is the original. 'bn' standardizes C_i and "
        "D_total with BatchNorm first: measured std(D)/std(C) is 10-21x "
        "unnormalized (3e4-9e5x at lambda_dac=0), so the classifier's effective "
        "share of the fused score is ~4.5%% and it is gradient-starved by "
        "construction. The BatchNorms are affine=False, so at eval time each is "
        "an exactly monotone standardization and neither branch's own AUC can "
        "change -- only what training learns does.",
    )

    # --- architecture: divergence estimation ---
    parser.add_argument("--window_sizes", type=int, nargs="+", default=[8, 32, 128])
    parser.add_argument(
        "--dlocal_loo",
        type=_str2bool,
        default=False,
        help="leave-one-out window statistics for D_local (removes the centre "
        "snippet from the mean/variance it is compared against). MEASURED AND "
        "NOT PROMISING: on the reference checkpoint's features this makes "
        "D_local worse, 63.30 -> 60.94 AUC. Kept only as a switchable ablation "
        "since that test used an encoder trained with loo=False. See "
        "models/divergence.py::local_divergence for the full write-up of why "
        "D_local is weak and which explanations were refuted.",
    )
    parser.add_argument(
        "--dlocal_agg",
        type=str,
        default="max",
        choices=["max", "mean", "softmax"],
        help="how per-window D_local scores are combined. Measured: 'max' "
        "(default, original) beats 'mean' by ~6 AUC with or without --dlocal_loo, "
        "so the original choice is right; 'softmax' (learnable weights, equal to "
        "'mean' at init) is the only variant worth spending a run on.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="D_global vs D_local mix (init value if --alpha_learnable). "
        "SUPERSEDES the old claim that alpha=1.0 was a free win: that was "
        "measured by overriding alpha at TEST time on models TRAINED at 0.5, "
        "which answers 'is D_local additive given fixed features', not 'does "
        "training without it learn better features'. D_local scores ~60 AUC "
        "alone on every checkpoint measured (a3/x3/d4) and dropping it at test "
        "time is a genuine free gain (x3 84.66->84.95, d4 85.28->85.53) -- but "
        "the thesis's contribution is centered on D_global/D_local jointly, so "
        "D_local is kept in training with a bounded, non-zero weight rather "
        "than removed. See --alpha_floor/--alpha_ceil.",
    )
    parser.add_argument(
        "--alpha_learnable",
        type=_str2bool,
        default=False,
        help="learn alpha via a floor/ceil-bounded sigmoid instead of holding it "
        "fixed. Has been False (fixed) for every run this project has logged, "
        "which is why trained_alpha reads exactly the --alpha value on every "
        "checkpoint measured -- alpha has never actually been learned.",
    )
    parser.add_argument(
        "--alpha_floor",
        type=float,
        default=0.0,
        help="lower bound on learnable alpha, i.e. D_global's minimum weight. "
        "0.0 = unbounded below (original behavior). Set > 0 to guarantee "
        "D_local can never be trained down to exactly its current dead weight.",
    )
    parser.add_argument(
        "--alpha_ceil",
        type=float,
        default=1.0,
        help="upper bound on learnable alpha, i.e. D_global's maximum weight, "
        "equivalently D_local's GUARANTEED minimum weight = 1 - alpha_ceil. "
        "1.0 = unbounded above (original behavior, alpha can reach the "
        "D_local-eliminating extreme that a1 showed trains worse anyway).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.5,
        help="classifier vs divergence mix in final score",
    )
    parser.add_argument(
        "--beta_learnable",
        type=_str2bool,
        default=True,
        help="learnable fusion weight beta. Load-bearing during joint training: "
        "with a FIXED beta the fused-score scale is static, the MIL/push margins "
        "are satisfied within a few joint steps, and every loss term collapses to "
        "~0 (no gradient -> joint stops learning and just drifts). A trainable "
        "beta keeps rescaling S so the margin stays unsatisfied longer, sustaining "
        "a learning signal through the joint stage.",
    )

    # --- losses ---
    parser.add_argument("--lambda_dac", type=float, default=3.0)
    parser.add_argument(
        "--m_mil",
        type=float,
        default=1.0,
        help="MIL ranking margin. MEASURED: the default 1.0 is far too small to "
        "teach. On the x3 checkpoint the achieved top-k separation max(S+) - "
        "max(S-) is mean 2.537 (std 0.566), so at m_mil=1.0 the hinge is active "
        "on only 2.0%% of pairs and mil_loss is exactly 0.0000 on 13%% of joint "
        "steps -- the primary objective emits no gradient for most of training. "
        "Active-pair fraction by margin: 1.0->2.0%%, 1.5->5.5%%, 2.0->15.6%%, "
        "2.5->41.0%%, 3.0->77.7%%. Corroborating: dead-hinge steps fell 37.4%% "
        "(a1) / 31.0%% (a2) -> 14.1%% (a3) / 13.1%% (x3) when score_norm=bn was "
        "added, and a3/x3 are the two best AUCs on record, so keeping this hinge "
        "live is the axis that has actually paid.",
    )
    parser.add_argument(
        "--mil_topk_ratio",
        type=float,
        default=0.0,
        help="k = ceil(ratio*T) snippets averaged on each side of the MIL "
        "ranking hinge. 0.0 (default) means k=1, i.e. the original plain max -- "
        "and topk(1).mean == max exactly, so the default path is numerically "
        "identical, not merely close. k=1 constrains 2 of 2*T numbers per video "
        "pair (0.5%% of a batch) and is solved by step 800 (hinge ~0.006) while "
        "AUC stalls at ~84; k>1 forces a *set* of snippets to be elevated.",
    )
    parser.add_argument(
        "--lambda_norm",
        type=float,
        default=0.0,
        help="weight on the dense normal-suppression term relu(S_norm - "
        "norm_tau).mean(). Every snippet of a normal video is known-normal, so "
        "this is exact frame-level supervision for half the training set that "
        "the k=1 ranking term throws away. 0.0 = off (original).",
    )
    parser.add_argument(
        "--norm_tau",
        type=float,
        default=0.0,
        help="hinge threshold for --lambda_norm. With the bounded sigmoid score "
        "and tau=0 the hinge never clips and the term is exactly mean(S_norm); "
        "the hinge form only matters for --score_norm bn, where it keeps the "
        "term bounded below instead of rewarding S_norm -> -inf.",
    )
    parser.add_argument(
        "--lambda_smooth",
        type=float,
        default=0.0,
        help="weight on temporal smoothness (S_t - S_{t-1})^2 over the abnormal "
        "bag (Sultani et al.). Real anomalies are contiguous, so this spreads "
        "the single confident snippet into a segment, which is what frame-level "
        "AUC rewards. 0.0 = off (original).",
    )
    parser.add_argument(
        "--lambda_sparse",
        type=float,
        default=0.0,
        help="weight on abnormal-bag sparsity relu(S_abn - sparse_tau).mean() "
        "(Sultani et al.), keeping the smoothed segment from covering the whole "
        "video. 0.0 = off (original). MEASURED HARMFUL AT sparse_tau=0 UNDER "
        "--score_norm bn: in d1_dense_s2022, corr(AUC, sparse_loss) = +0.665 "
        "over 140 joint evals, i.e. every step the optimizer took on this term "
        "cost AUC, and the run inverted (AUC 0.39 at step 790, below chance). "
        "See --sparse_tau; do not enable this with sparse_tau=0 and bn.",
    )
    parser.add_argument(
        "--sparse_tau",
        type=float,
        default=0.0,
        help="dead zone for --lambda_sparse: only snippets scoring above tau are "
        "penalized. 0.0 reproduces the original term. Sultani's sparsity assumed "
        "a sigmoid score in [0,1], where relu(S)=S is bounded below by a hard "
        "floor at 0. Under --score_norm bn the fused score is standardized and "
        "unbounded, so at tau=0 the term is minimized by driving the abnormal "
        "half BELOW the normal half -- it inverts the ranking, and it does so "
        "unopposed because L_MIL reaches exactly 0.0000 (zero gradient) late in "
        "training while sparsity is still live. A tau of about 1.0 restores the "
        "intended meaning on a standardized score -- 'few snippets should exceed "
        "one standard deviation' -- and gives the bulk of the distribution a "
        "gradient-free region it cannot be pushed through.",
    )
    parser.add_argument("--m_push", type=float, default=1.0, help="push-loss margin")
    parser.add_argument(
        "--dac_topk_ratio",
        type=float,
        default=0.1,
        help="push-loss abnormal snippet top-k ratio",
    )
    # NOTE: a --lambda_decorr flag (branch-decorrelation penalty,
    # corr(C, D_global)^2) was added and reverted on 2026-07-29 after run
    # l_decorr_s2022 diverged -- AUC 82.35 -> 68.06 while the penalty itself
    # sat fully satisfied at ~0. See the REFUTED block in
    # losses/loss_computer.py's docstring for the mechanism and for the
    # lambda_smooth evidence that already contradicted the hypothesis.

    # --- prototype EMA ---
    parser.add_argument(
        "--proto_momentum", type=float, default=0.9, help="Stage-2 EMA momentum (mu/sigma2)"
    )
    parser.add_argument(
        "--proto_momentum_pi",
        type=float,
        default=0.98,
        help="Stage-2 EMA momentum for pi specifically; slower than proto_momentum "
        "so responsibility shares can't swing sharply batch-to-batch",
    )
    parser.add_argument(
        "--revive_mu_blend",
        type=float,
        default=0.7,
        help="on revival, new_mu = revive_mu_blend*old_mu + (1-revive_mu_blend)*"
        "target_point instead of an instant full jump; lower = bigger single-"
        "event jump, higher = gentler but may take multiple revival events to "
        "fully relocate a dead prototype",
    )
    parser.add_argument(
        "--pi_floor",
        type=float,
        default=0.02,
        help="minimum pi value enforced every EMA update (post-blend, pre-"
        "renormalize), so no component's softmax weight can decay to the "
        "point of permanent lock-out and require a disruptive hard revival",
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
    parser.add_argument(
        "--freeze_proto_in_joint",
        type=_str2bool,
        default=True,
        help="if True, hold prototypes fixed at their (reinit) values through "
        "the entire joint stage instead of EMA-updating them. The full-run "
        "trajectory shows AUC falls whenever EMA drifts the prototypes and the "
        "rich-get-richer pi loop re-collapses them over ~700 joint steps; "
        "freezing turns them into fixed statistical anchors that L_DAC pulls "
        "features toward, removing the collapse/revival machinery entirely.",
    )
    parser.add_argument(
        "--revive_after",
        type=int,
        default=40,
        help="consecutive starved EMA updates before a dead prototype is reseeded",
    )
    parser.add_argument(
        "--revive_frac",
        type=float,
        default=0.1,
        help="a prototype counts as starved this step if its responsibility "
        "mass is below revive_frac * (fair share = batch_size/K)",
    )
    parser.add_argument(
        "--revive_pi_scale",
        type=float,
        default=0.1,
        help="revived prototype's initial pi = revive_pi_scale * (mean pi of "
        "surviving prototypes); small values give it a toehold instead of an "
        "instant equal share, to avoid shocking the softmax responsibility "
        "landscape on revival",
    )

    # --- Stage 0: K-Means prototype initialization ---
    parser.add_argument("--kmeans_passes", type=int, default=1)
    parser.add_argument("--kmeans_batch_size", type=int, default=1024)
    parser.add_argument("--skip_stage0", action="store_true")
    parser.add_argument(
        "--reinit_proto_at_joint",
        type=_str2bool,
        default=True,
        help="re-run Stage-0 K-Means (using the now warmup-trained encoder) "
        "right at the warmup->joint boundary. Stage-0 normally runs once on "
        "the untrained network before warmup; by the time joint stage starts "
        "the encoder's output distribution has shifted from 300+ warmup "
        "steps, leaving the original prototypes stale relative to the current "
        "feature space. Re-fitting them here removes that mismatch instead "
        "of the network having to reconcile against a moving target.",
    )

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
