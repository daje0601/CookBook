"""Sinusoidal Positional Encoding (Vaswani et al., 2017, Eq. 5-6).

학습 파라미터가 아니라 결정론적 함수이므로 `register_buffer` 로 저장한다.

Shape contract (Design §3.2):
    forward(x): (B, T, d_model) -> (B, T, d_model)

수식:
    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
"""

import math

import torch
import torch.nn as nn
from torch import Tensor


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal PE, got {d_model}")

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(math.log(10000.0) / d_model)
        )  # (d_model/2,)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model) — batch broadcast
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, d_model)
        T = x.size(1)
        if T > self.pe.size(1):
            raise ValueError(
                f"input length {T} exceeds PE max_len {self.pe.size(1)}"
            )
        return x + self.pe[:, :T, :]
