"""Encoder: EncoderLayer 와 Encoder.

논문 §3.1 (Encoder Stack: N=6 identical layers).

EncoderLayer 구조:
    x ──► SublayerConnection( self-attention ) ──► SublayerConnection( FFN ) ──► out

Encoder 구조:
    tokens ──► Embedding(* sqrt(d_model)) + PositionalEncoding ──► Dropout
           ──► [ EncoderLayer × N ] ──► out

Shape contracts (Design §3.2):
    EncoderLayer.forward(x, src_mask): (B, T_src, d_model) -> (B, T_src, d_model)
    Encoder.forward(tokens, src_mask): (B, T_src) -> (B, T_src, d_model)

`src_mask` 는 `create_padding_mask(tokens, pad_id)` 출력 — shape `(B, 1, 1, T_src)`, bool.
self-attention의 모든 query 위치가 같은 source mask 를 공유한다.
"""

import math

import torch.nn as nn
from torch import Tensor

from .attention import MultiHeadAttention
from .feedforward import PositionWiseFFN
from .positional_encoding import PositionalEncoding
from .sublayer import SublayerConnection


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dff: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionWiseFFN(d_model, dff, dropout)
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)

    def forward(self, x: Tensor, src_mask: Tensor | None = None) -> Tensor:
        # x: (B, T_src, d_model)
        x = self.sublayer1(x, lambda z: self.self_attn(z, z, z, src_mask)[0])
        x = self.sublayer2(x, self.ffn)
        return x  # (B, T_src, d_model)


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        dff: int,
        max_len: int,
        dropout: float,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, dff, dropout) for _ in range(num_layers)]
        )

    def forward(self, tokens: Tensor, src_mask: Tensor | None = None) -> Tensor:
        # tokens: (B, T_src)
        x = self.embedding(tokens) * math.sqrt(self.d_model)  # (B, T_src, d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return x  # (B, T_src, d_model)
