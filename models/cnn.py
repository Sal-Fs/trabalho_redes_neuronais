
import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(self, n_features, t_in, t_out, n_targets,
                 channels=32, n_layers=3, kernel_size=5,
                 dropout=0.1, hidden=64, dilated=0):
        super().__init__()
        self.t_out = t_out
        self.n_targets = n_targets

        blocks = []
        in_ch = n_features
        for i in range(int(n_layers)):
            dil = 2 ** i if int(dilated) else 1
            blocks += [
                nn.Conv1d(in_ch, int(channels), int(kernel_size),
                          padding="same", dilation=dil),
                nn.BatchNorm1d(int(channels)),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_ch = int(channels)
        self.conv = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.Linear(2 * in_ch, int(hidden)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden), t_out * n_targets),
        )

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        feat = torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1)
        y = self.head(feat)
        return y.view(-1, self.t_out, self.n_targets)