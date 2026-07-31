import torch.nn as nn
import torch.nn.functional as F

from .mil_loss import MILLoss
from .dac_loss import DACLoss


class LossComputer(nn.Module):
    """Stage-gated combination of the losses:

        Stage "warmup": L = L_MIL + regularizers
        Stage "joint":  L = L_MIL + regularizers + lambda_dac * L_DAC

    The regularizer terms below all default to weight 0.0, so the default total
    is exactly the original L_MIL (+ lambda_dac * L_DAC in joint) and the
    reference numbers stay reproducible. They address a specific measured
    defect: L_MIL with k=1 constrains 0.5% of the snippets in a batch and is
    essentially solved by step 800 (hinge ~0.006) while frame-level AUC sits at
    ~84 -- the objective the model optimizes has stopped tracking the metric the
    model is scored on. Each term below feeds *dense* signal back in.

    They apply in both warmup and joint, since they are properties of the MIL
    score and not of the prototype geometry. That keeps the lambda_dac=0 vs
    lambda_dac>0 control exact: both arms get identical regularizers and still
    diverge only from step 301 onward.

    L_norm (lambda_norm): every snippet of a *normal* video is guaranteed
        normal, so normal videos carry exact, noise-free, frame-level labels for
        half the training set -- of which the k=1 ranking term uses one snippet
        per video. This is the single largest unexploited supervision signal in
        the setup. Written as a hinge relu(S_norm - norm_tau) rather than a bare
        mean so it is bounded below by 0 and therefore well-posed for an
        unbounded (score_norm="bn") fused score too; with the original bounded
        sigmoid score and norm_tau=0 the hinge is never clipped and it reduces
        exactly to mean(S_norm).

    L_smooth (lambda_smooth) and L_sparse (lambda_sparse): the two original
        Sultani et al. regularizers, on the abnormal bag. Real anomalies are
        temporally contiguous, so penalizing (S_t - S_{t-1})^2 propagates the
        one confident high snippet to its neighbours -- turning a spike into a
        segment, which is what frame-level AUC actually rewards. Sparsity keeps
        that segment from growing to cover the whole video.

    MEASURED: L_norm works as designed and L_sparse at sparse_tau=0 is actively
    harmful under score_norm="bn". Run d1_dense_s2022 (lambda_norm 0.5,
    lambda_sparse 0.1, bn, logit classifier) diverged: best AUC 84.23 vs the
    84.66 control, jMean 76.90 vs 82.77, tail350 71.94 vs 83.05, and it touched
    AUC 0.39 at step 790 -- below chance, i.e. an inverted ranking. Over the 140
    joint evals, corr(AUC, sparse_loss) = +0.665, the largest of any term
    (mil +0.19, norm +0.10, dac +0.22): every step of progress on sparsity cost
    AUC. corr(AUC, S_std) = +0.592 confirms the mechanism is distributional
    compression of the abnormal half. L_norm by contrast converged 0.075 ->
    0.005 with corr(AUC, norm_loss) = +0.10, i.e. cheap and compatible.

    Why: Sultani's sparsity assumed a sigmoid score in [0,1], where relu(S) = S
    is floored at 0. score_norm="bn" standardizes the fused score, so it is
    zero-centered, unbounded below, and has its std pinned by BatchNorm -- the
    term cannot be satisfied by shrinking the scale, only by pushing the
    abnormal half below the normal half. It does that unopposed because L_MIL
    constrains only the top topk_ratio of each bag and reaches *exactly* 0.0000
    (steps 805/840/915/1000), at which point a satisfied hinge emits no gradient
    and sparsity is the sole live term acting on the score. Use --sparse_tau
    (~1.0 on a standardized score) to give the bulk of the distribution a
    gradient-free region; tau=0 reproduces the broken form.

    REFUTED AND REMOVED (2026-07-29): a branch-decorrelation term, corr(C,
    D_global)^2 over the batch, was added here and reverted the same day.
    Rationale had been evaluate.py --grid's printed diagnostic that fusion
    GAIN scales inversely with corr(classifier, D_global) (0.92-0.97 on every
    checkpoint). That reasoning was wrong: both branches predict the same
    labels, so two accurate predictors of the same target are necessarily
    correlated, and driving corr -> 0 forces at least one branch to stop
    tracking ground truth. Nothing in the term opposes that. Run
    l_decorr_s2022 (lambda_decorr=1.0, K=8, seed 2022) confirmed it
    destructively: decorr_loss sat at ~0.0002-0.005 for the whole run (term
    fully satisfied) while AUC fell 82.35 @step63 -> 68.06 @step497, i.e. the
    penalty was satisfied precisely BY destroying the branches. Killed at
    ~step 620.

    Corroborating evidence that was already available and should have been
    weighted first: lambda_smooth decorrelates the branches as a side effect,
    and peak AUC fell MONOTONICALLY as it did -- corr 0.920 -> 86.25 AUC
    (baseline), 0.827 -> 86.13 (lambda_smooth 0.3), 0.794 -> 85.90
    (lambda_smooth 1.0). In this architecture lower branch correlation tracks
    LOWER peak AUC, the opposite of the hypothesis. Do not revisit this axis
    (including hinged/dead-zone variants such as relu(corr - tau)^2) without
    new evidence overturning those three points: marginal fusion gain is not
    total performance.
    """

    def __init__(self, args):
        super().__init__()
        self.mil_loss = MILLoss(m_mil=args.m_mil, topk_ratio=args.mil_topk_ratio)
        self.dac_loss = DACLoss(m_push=args.m_push, topk_ratio=args.dac_topk_ratio)
        self.lambda_dac = args.lambda_dac
        self.lambda_norm = args.lambda_norm
        self.norm_tau = args.norm_tau
        self.lambda_smooth = args.lambda_smooth
        self.lambda_sparse = args.lambda_sparse
        self.sparse_tau = args.sparse_tau

    def forward(self, result, stage):
        loss = {}

        mil = self.mil_loss(result)
        loss["mil_loss"] = mil
        total = mil

        S = result["S"]
        half = S.shape[0] // 2
        S_norm, S_abn = S[:half], S[half:]

        if self.lambda_norm > 0:
            l_norm = F.relu(S_norm - self.norm_tau).mean()
            loss["norm_loss"] = l_norm
            total = total + self.lambda_norm * l_norm

        if self.lambda_smooth > 0:
            l_smooth = ((S_abn[:, 1:] - S_abn[:, :-1]) ** 2).mean()
            loss["smooth_loss"] = l_smooth
            total = total + self.lambda_smooth * l_smooth

        if self.lambda_sparse > 0:
            l_sparse = F.relu(S_abn - self.sparse_tau).mean()
            loss["sparse_loss"] = l_sparse
            total = total + self.lambda_sparse * l_sparse

        if stage == "joint":
            dac, pull, push = self.dac_loss(result)
            loss["dac_loss"] = dac
            loss["pull_loss"] = pull
            loss["push_loss"] = push
            total = total + self.lambda_dac * dac

        loss["total_loss"] = total
        return total, loss
