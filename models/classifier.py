import torch.nn as nn


class MILClassifier(nn.Module):
    """Lightweight MIL classifier operating directly on the Transformer output
    z_i, independent of the prototype/gating/divergence branch.

    Two heads are available via `arch`:

    "shallow" (default, original): Conv1D -> ReLU -> Conv1D [-> Sigmoid].
        Receptive field 5 snippets, no normalization, no regularization.

    "deep": Conv1D -> GroupNorm -> GELU -> Dropout -> dilated Conv1D -> GELU
        -> Dropout -> 1x1 Conv1D [-> Sigmoid].
        Same order of parameter count, but a wider receptive field (RF = 3 +
        2*dilation snippets; 7 at the default dilation=2, corrected from an
        earlier "9" in this docstring which mis-added the first layer's
        contribution) and dropout in the branch that currently has no
        regularization at all.

        MEASURED: widening `hidden` (128->256) at fixed dilation=2 made things
        worse (d4b_deeper: 84.48 vs d4's 3-seed mean 85.19+-0.07, outside seed
        noise). Going from shallow (RF 5) to this deep head (RF 7) was the one
        change this project has found that helped (+0.4-0.6 AUC standalone).
        So the productive axis is RECEPTIVE FIELD, not parameter count -- use
        `dilation` to extend it further, not `hidden`.

    `use_sigmoid` controls whether the head emits a bounded score in (0,1) or a
    raw logit. The bounded form is the original, but it interacts badly with the
    fused MIL margin: the classifier's maximum possible contribution to
    max(S+) - max(S-) is beta*1.0 ~ 0.5 against m_mil = 1.0, so the branch can
    never satisfy its own loss and is driven to saturation instead (measured:
    C = 1.0000 +/- 0.0002 across the whole test set in the lambda_dac=0 runs).
    Emit a logit and let MCASDNet's score normalization put the two branches on
    a common scale instead -- see MCASDNet.score_norm.

    Note on checkpoint compatibility: with arch="shallow" the parameterized
    submodules stay at Sequential indices 0 and 2 whether or not the trailing
    Sigmoid is present, so state_dict keys are identical to the original head
    in both cases and old checkpoints load with strict=True.
    """

    def __init__(self, C, hidden=128, arch="shallow", use_sigmoid=True, dropout=0.3, dilation=2):
        super().__init__()
        self.arch = arch
        self.use_sigmoid = use_sigmoid

        if arch == "shallow":
            layers = [
                nn.Conv1d(C, hidden, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv1d(hidden, 1, kernel_size=3, stride=1, padding=1),
            ]
        elif arch == "deep":
            layers = [
                nn.Conv1d(C, hidden, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(min(8, hidden), hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                # padding=dilation keeps T fixed for kernel_size=3, stride=1.
                # dilation=2 (the original constant) is the default so old
                # commands/checkpoints are unaffected; RF = 3 + 2*dilation.
                nn.Conv1d(hidden, hidden, kernel_size=3, stride=1, padding=dilation, dilation=dilation),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden, 1, kernel_size=1),
            ]
        else:
            raise ValueError(f"unknown clf_arch: {arch}")

        if use_sigmoid:
            layers.append(nn.Sigmoid())

        self.net = nn.Sequential(*layers)

    def forward(self, z):
        """z: (B,T,C) -> C_i: (B,T)"""
        x = z.permute(0, 2, 1)  # (B,C,T)
        x = self.net(x)  # (B,1,T)
        return x.squeeze(1)  # (B,T)
