"""Models for log-PSD input of shape [batch, 19 channels, 357 frequencies]."""
import torch
import torch.nn as nn


class SpectrumEncoder(nn.Module):
    """Small 1D CNN that turns ONE channel's spectrum [1, F] into a D-dim vector.

    The same weights are used for all 19 electrodes ("shared"), so the network learns one
    set of spectral patterns (e.g. "alpha peak shifted to theta") and applies it everywhere.
    This keeps the parameter count small, which matters with only ~70 training subjects.
    """

    def __init__(self, d=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),                                   # 357 -> 178 bins (0.25 Hz)
            nn.Conv1d(16, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),                                   # 178 -> 89 bins  (0.5 Hz)
            nn.Conv1d(32, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            # Keep WHERE on the frequency axis a pattern occurs: pool to 11 coarse bins
            # (~4 Hz each) instead of one global average. A global average would make the
            # model blind to frequency position, but "the peak moved from 10 Hz to 6 Hz"
            # (slowing) is exactly the information we need.
            nn.AdaptiveAvgPool1d(11),
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(32 * 11, d), nn.ReLU(),
        )

    def forward(self, x):            # x: [N, 1, F]
        return self.net(x)           # [N, D]


class AttentionPool(nn.Module):
    """Weighted average over electrodes; the weights are learned and sum to 1 (softmax).

    The weights tell us which electrodes the model relied on -> built-in explainability.
    """

    def __init__(self, d=32, hidden=16):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h):                                   # h: [B, C, D]
        alpha = torch.softmax(self.score(h).squeeze(-1), dim=1)  # [B, C]
        return (alpha.unsqueeze(-1) * h).sum(1), alpha       # [B, D], [B, C]


class PSDAttnCNN(nn.Module):
    """[B,C,F] -> [B*C,1,F] -> shared 1D CNN -> [B,C,D] (+ electrode embedding)
    -> attention pooling over electrodes -> [B,D] -> linear classifier."""

    def __init__(self, n_channels=19, n_classes=3, d=32, dropout=0.3):
        super().__init__()
        self.encoder = SpectrumEncoder(d)
        # Learned electrode identity: lets the model know WHERE a spectrum was recorded,
        # because the shared encoder alone cannot tell Fp1 from O2.
        self.electrode = nn.Parameter(torch.zeros(1, n_channels, d))
        self.pool = AttentionPool(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))
        self.last_attention = None

    def forward(self, x):
        b, c, f = x.shape
        h = self.encoder(x.reshape(b * c, 1, f)).reshape(b, c, -1) + self.electrode
        z, alpha = self.pool(h)
        self.last_attention = alpha.detach()
        return self.head(z)


class PSD2DCNN(nn.Module):
    """Comparison model: treats the 19 x 357 log-PSD as a one-channel image [B,1,C,F].

    Kernels span 3 neighbouring rows, so electrode ORDER matters here (rows follow the
    file order Fp1, Fp2, F3, ... which is only partly spatial). Documented as a limitation.
    """

    def __init__(self, n_channels=19, n_classes=3, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(3, 9), padding=(1, 4)), nn.BatchNorm2d(8), nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(8, 16, kernel_size=(3, 7), padding=(1, 3)), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(16, 16, kernel_size=(3, 5), padding=(1, 2)), nn.BatchNorm2d(16), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 11)),     # average over electrodes, keep 11 frequency bins
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(16 * 11, n_classes))

    def forward(self, x):
        return self.head(self.net(x.unsqueeze(1)))


MODELS = {"attn1d": PSDAttnCNN, "cnn2d": PSD2DCNN}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
