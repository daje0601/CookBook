"""Decoder: DecoderLayer 와 Decoder.

논문 §3.1 (Decoder Stack: N=6 identical layers, with 3 sublayers per layer).

DecoderLayer 구조 (Encoder 와 다른 점은 ② cross-attention 이 끼어 있는 것):
    x ──► SubConn( masked self-attention ) ──► SubConn( cross-attention ) ──► SubConn( FFN ) ──► out
              (look_ahead_mask)                  (Q=dec, K=V=enc_out, src_mask)

Decoder 구조:
    tokens ──► Embedding(* sqrt(d_model)) + PositionalEncoding ──► Dropout
           ──► [ DecoderLayer × N ] (각 층이 enc_out 을 봄) ──► out

Shape contracts (Design §3.2):
    DecoderLayer.forward(x, enc_out, look_ahead_mask, src_mask):
        x: (B, T_tgt, d_model), enc_out: (B, T_src, d_model)
        -> (B, T_tgt, d_model)
    Decoder.forward(tokens, enc_out, look_ahead_mask, src_mask):
        tokens: (B, T_tgt), enc_out: (B, T_src, d_model)
        -> (B, T_tgt, d_model)

Mask 컨벤션:
    look_ahead_mask: 일반적으로 `combine_decoder_masks(tgt_tokens, pad_id)` 의 출력.
                     shape `(B, 1, T_tgt, T_tgt)`. look-ahead AND target-padding 결합.
    src_mask:        `create_padding_mask(src_tokens, pad_id)` 의 출력.
                     shape `(B, 1, 1, T_src)`. encoder side padding 만 가린다.
"""

import math

import torch.nn as nn
from torch import Tensor

from .attention import MultiHeadAttention
from .feedforward import PositionWiseFFN
from .positional_encoding import PositionalEncoding
from .sublayer import SublayerConnection


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dff: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionWiseFFN(d_model, dff, dropout)
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)
        self.sublayer3 = SublayerConnection(d_model, dropout)

    def forward(
        self,
        x: Tensor,
        enc_out: Tensor,
        look_ahead_mask: Tensor | None = None,
        src_mask: Tensor | None = None,
    ) -> Tensor:
        # x:       (B, T_tgt, d_model)
        # enc_out: (B, T_src, d_model)

        # ① masked self-attention
        x = self.sublayer1(
            x,
            lambda z: self.self_attn(z, z, z, look_ahead_mask)[0],
        )
        # ② encoder-decoder cross-attention (Q from decoder, K=V from encoder)
        x = self.sublayer2(
            x,
            lambda z: self.cross_attn(z, enc_out, enc_out, src_mask)[0],
        )
        # ③ position-wise FFN
        x = self.sublayer3(x, self.ffn)
        return x  # (B, T_tgt, d_model)


class Decoder(nn.Module):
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
            [DecoderLayer(d_model, num_heads, dff, dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        tokens: Tensor,
        enc_out: Tensor,
        look_ahead_mask: Tensor | None = None,
        src_mask: Tensor | None = None,
    ) -> Tensor:
        # tokens: (B, T_tgt)
        x = self.embedding(tokens) * math.sqrt(self.d_model)  # (B, T_tgt, d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, enc_out, look_ahead_mask, src_mask)
        return x  # (B, T_tgt, d_model)
