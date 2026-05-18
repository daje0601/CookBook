"""Transformer 논문(Attention Is All You Need) PyTorch 재현 패키지.

각 모듈은 짝을 이루는 `notebooks/NN_<module>.ipynb` 에서 입출력을 시각화한다.
명세는 `docs/02-design/features/transformer-reproduction.design.md` §3 (Tensor Contracts).
"""

from .attention import MultiHeadAttention, scaled_dot_product_attention
from .config import TransformerConfig
from .decoder import Decoder, DecoderLayer
from .encoder import Encoder, EncoderLayer
from .feedforward import PositionWiseFFN
from .masking import (
    combine_decoder_masks,
    create_look_ahead_mask,
    create_padding_mask,
)
from .model import Transformer
from .positional_encoding import PositionalEncoding
from .sublayer import SublayerConnection

__all__ = [
    "TransformerConfig",
    "PositionalEncoding",
    "create_padding_mask",
    "create_look_ahead_mask",
    "combine_decoder_masks",
    "scaled_dot_product_attention",
    "MultiHeadAttention",
    "PositionWiseFFN",
    "SublayerConnection",
    "EncoderLayer",
    "Encoder",
    "DecoderLayer",
    "Decoder",
    "Transformer",
]
