"""BiLSTM equalizer: the recurrent baseline for the architecture comparison (2026-11-12).

Input [B, C_in, 2L] (2 samples/symbol, like TCNN and BiMamba) is regrouped to one feature
vector per symbol (2 * C_in values), passed through a stack of bidirectional LSTM layers and a
linear head: output [B, C_out, L], one level estimate per symbol and output channel.

Complexity (counted in p2eq/complexity.py, same convention as the other models): per symbol
and per direction, an LSTM layer with input size I and hidden size H costs 4H(I + H) for the
gate matrices plus 3H for the element-wise products of the cell update; the head 2H * C_out.
"""
import torch.nn as nn


class BiLSTMEqualizer(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, hidden=40, n_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2 * in_channels, hidden_size=hidden, num_layers=n_layers,
                            batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, out_channels)
        self.receptive_field = None                         # unbounded (recurrent, both directions)

    def forward(self, x):
        b, c, t2 = x.shape
        n = t2 // 2
        z = x[:, :, :2 * n].reshape(b, c, n, 2).permute(0, 2, 1, 3).reshape(b, n, 2 * c)   # [B, L, 2C]
        y, _ = self.lstm(z)                                 # [B, L, 2H]
        return self.head(y).transpose(1, 2)                 # [B, C_out, L]
