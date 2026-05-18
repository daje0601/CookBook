"""Position-wise Feed-Forward Network.

논문 §3.3 (Position-wise Feed-Forward Networks).

수식:
    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2

"Position-wise" 의 의미:
    같은 FFN(같은 가중치)이 시퀀스의 모든 위치에 독립적으로 적용된다.
    위치 i 의 출력은 위치 i 의 입력만으로 결정되며 다른 위치와 상호작용하지 않는다.
    (위치 간 상호작용은 이미 attention sublayer에서 처리됨)

Shape contract (Design §3.2):
    forward(x): (B, T, d_model) -> (B, T, d_model)

Dropout 배치 (Design §10.4):
    원 논문 수식에는 FFN 내부 dropout이 없으나, 관용적으로 ReLU 와 두 번째 Linear
    사이에 dropout 을 둔다. SublayerConnection 의 dropout (Step 6) 과는 별개.
"""

import torch.nn as nn
from torch import Tensor


class PositionWiseFFN(nn.Module):
    def __init__(self, d_model: int, dff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, dff)
        self.linear2 = nn.Linear(dff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, d_model)
        # 출력: (B, T, d_model)
        return self.linear2(self.dropout(self.relu(self.linear1(x))))
