import torch
from torch import nn


class LSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        t_in: int,
        t_out: int,
        n_targets: int,
        hidden: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.t_out = t_out
        self.n_targets = n_targets

        rnn_dropout = dropout if num_layers > 1 else 0.0

        self.rnn = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, t_out * n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last_hidden = self.drop(out[:, -1, :])
        y = self.head(last_hidden)
        return y.view(-1, self.t_out, self.n_targets)