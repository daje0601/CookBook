"""잔차 연결(Residual Connection) + Layer Normalization 래퍼.

논문 §3.1 "We employ a residual connection around each of the two sub-layers,
followed by layer normalization."

수식 (post-LN, 원 논문 형태):
    LayerNorm(x + Dropout(Sublayer(x)))

여기서 `Sublayer(·)` 는 self-attention 또는 position-wise FFN.
SublayerConnection 은 어느 sublayer 가 오는지에 의존하지 않도록 `callable` 로 받는다.

Shape contract (Design §3.2):
    forward(x, sublayer): (B, T, d_model) -> (B, T, d_model)

Note (Design §6.2): 학습 안정성을 위해 pre-LN 변형도 흔히 쓰이나, 본 재현은
논문 원본 post-LN 을 따른다.
"""

from typing import Callable

import torch.nn as nn
from torch import Tensor


class SublayerConnection(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        sublayer: Callable[[Tensor], Tensor],
    ) -> Tensor:
        # x: (B, T, d_model)
        # sublayer: x -> Tensor with same shape as x
        # 반환: LN(x + Dropout(sublayer(x))), shape (B, T, d_model)
        return self.norm(x + self.dropout(sublayer(x)))
