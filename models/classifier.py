import torch.nn as nn


class MILClassifier(nn.Module):
    """Lightweight MIL classifier: Conv1D -> ReLU -> Conv1D -> Sigmoid.

    Operates directly on the Transformer output z_i, independent of the
    prototype/gating/divergence branch.
    """

    def __init__(self, C, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(C, hidden, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z):
        """z: (B,T,C) -> C_i: (B,T)"""
        x = z.permute(0, 2, 1)  # (B,C,T)
        x = self.net(x)  # (B,1,T)
        return x.squeeze(1)  # (B,T)
