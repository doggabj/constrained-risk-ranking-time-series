from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn

@dataclass
class LSTMConfig:
    seq_len: int = 20
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.1
    batch_size: int = 64
    lr: float = 1e-3
    epochs: int = 8

class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        y = self.head(last).squeeze(-1)
        return y
