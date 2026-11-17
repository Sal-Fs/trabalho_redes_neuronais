"""MLP (membro A): achata a janela de 60 s x 8 valores e passa por camadas densas até às 10 saídas."""
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_features, t_in, t_out, n_targets, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.t_out = t_out
        self.n_targets = n_targets

        blocks = []
        size_in = t_in * n_features  # 60 * 8 = 480
        for _ in range(layers):
            blocks += [nn.Linear(size_in, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size_in = hidden
        blocks.append(nn.Linear(size_in, t_out * n_targets))  # 10 saídas
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        # x: [batch, 60, 8] -> [batch, 480] -> [batch, 10] -> [batch, 10, 1]
        y = self.net(x.flatten(1))
        return y.view(-1, self.t_out, self.n_targets)
