"""Scaled Dot-Product Attention 과 Multi-Head Attention.

논문 §3.2.1 (Scaled Dot-Product Attention)과 §3.2.2 (Multi-Head Attention).

수식:
    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
        where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

Shape contracts (Design §3.2):
    scaled_dot_product_attention(q, k, v, mask):
        q, k: (B, H, T_q, d_k), v: (B, H, T_k, d_v)
        mask: broadcastable to (B, H, T_q, T_k) or None  (True=keep, False=mask)
        returns: (output: (B, H, T_q, d_v), attn: (B, H, T_q, T_k))

    MultiHeadAttention(d_model, num_heads).forward(q, k, v, mask):
        q: (B, T_q, d_model), k, v: (B, T_k, d_model)
        mask: (B, 1, T_q or 1, T_k) or None
        returns: (output: (B, T_q, d_model), attn: (B, H, T_q, T_k))
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    # q, k: (B, H, T_q, d_k)
    # v:    (B, H, T_k, d_v)
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # (B, H, T_q, T_k)

    if mask is not None:
        # mask: True = keep, False = mask out
        scores = scores.masked_fill(~mask, float("-inf"))

    attn = F.softmax(scores, dim=-1)  # (B, H, T_q, T_k)
    output = torch.matmul(attn, v)    # (B, H, T_q, d_v)
    return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model({d_model}) must be divisible by num_heads({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split_heads(self, x: Tensor) -> Tensor:
        # (B, T, d_model) -> (B, H, T, d_k)
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

    def _combine_heads(self, x: Tensor) -> Tensor:
        # (B, H, T, d_k) -> (B, T, d_model)
        B, H, T, d_k = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * d_k)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # q: (B, T_q, d_model), k, v: (B, T_k, d_model)
        q = self._split_heads(self.w_q(q))  # (B, H, T_q, d_k)
        k = self._split_heads(self.w_k(k))  # (B, H, T_k, d_k)
        v = self._split_heads(self.w_v(v))  # (B, H, T_k, d_v=d_k)

        output, attn = scaled_dot_product_attention(q, k, v, mask)
        output = self._combine_heads(output)  # (B, T_q, d_model)
        output = self.w_o(output)              # (B, T_q, d_model)
        return output, attn
