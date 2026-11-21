import torch
from torch import nn


class Transformer(nn.Module):
    def __init__(self, n_features, t_in, t_out, n_targets, d_model=64, n_heads=4, n_layers=2, ff=128, dropout=0.1):
        super().__init__()
        self.t_out, self.n_targets = t_out, n_targets
        self.embed = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, t_in, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=ff, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.head = nn.Linear(2 * d_model, t_out * n_targets)

    def forward(self, x):
        h = self.encoder(self.embed(x) + self.pos)
        # The target is the change from the last second, so that step is kept beside the window average.
        features = torch.cat([h[:, -1], h.mean(dim=1)], dim=1)
        return self.head(features).view(-1, self.t_out, self.n_targets)
