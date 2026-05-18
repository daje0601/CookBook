"""Transformer 하이퍼파라미터 설정.

논문 §3 (Model Architecture) 기준. d_model 은 num_heads 로 나누어 떨어져야 한다
(`d_k = d_model // num_heads`).

Design §3.1 Shape Notation Table 참조.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size_src: int = 200
    vocab_size_tgt: int = 200
    num_layers: int = 2
    d_model: int = 64
    num_heads: int = 4
    dff: int = 256
    dropout: float = 0.1
    max_len: int = 64
    pad_id: int = 0

    @property
    def d_k(self) -> int:
        return self.d_model // self.num_heads

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model({self.d_model}) must be divisible by num_heads({self.num_heads})"
            )
        if self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
