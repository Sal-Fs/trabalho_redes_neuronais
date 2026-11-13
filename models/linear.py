"""Linear reference: one affine map from the flattened window to all target steps. Pipeline check, not a compared model."""
from torch import nn


class Linear(nn.Module):
    def __init__(self, n_features, t_in, t_out, n_targets):
        super().__init__()
        self.t_out, self.n_targets = t_out, n_targets
        self.fc = nn.Linear(t_in * n_features, t_out * n_targets)

    def forward(self, x):
        return self.fc(x.flatten(1)).view(-1, self.t_out, self.n_targets)
