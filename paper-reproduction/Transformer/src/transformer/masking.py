"""Attention masking 유틸.

논문 §3.2.3 (Applications of Attention). Self-attention과 cross-attention 내부에서
attention score 행렬에 곱해질 mask 를 만든다.

Convention (Design §3.3):
    - 모든 mask는 bool 텐서. True = keep, False = mask out.
    - shape은 attention score `(B, H, T_q, T_k)` 에 broadcast 가능하게 4D로 반환.
    - 적용은 attention 내부에서 `scores.masked_fill(~mask, float('-inf'))`.

제공 함수:
    - `create_padding_mask(tokens, pad_id)`: `<pad>` 토큰 위치를 가린다.
    - `create_look_ahead_mask(size)`: 디코더 self-attention에서 미래 토큰을 가린다.
    - `combine_decoder_masks(...)`: 위 두 마스크를 AND 결합해 디코더 self-attn 마스크를 만든다.
"""

import torch
from torch import Tensor


def create_padding_mask(tokens: Tensor, pad_id: int = 0) -> Tensor:
    """Padding 토큰(`pad_id`) 위치를 False로 마킹한다.

    Args:
        tokens: `(B, T)` 정수 토큰 시퀀스.
        pad_id: padding 토큰의 id. 기본값 0.

    Returns:
        `(B, 1, 1, T)` bool 텐서. True = keep, False = pad.
        attention score `(B, H, T_q, T_k)` 와 broadcast 가능.
    """
    if tokens.dim() != 2:
        raise ValueError(f"tokens must be 2D (B, T), got shape {tuple(tokens.shape)}")
    return (tokens != pad_id)[:, None, None, :]


def create_look_ahead_mask(size: int, device: torch.device | None = None) -> Tensor:
    """디코더 self-attention에서 미래 토큰을 가리는 하삼각 마스크.

    시점 `t` 의 query 는 시점 `0..t` 의 key 만 볼 수 있다 (`t+1..` 은 미래라 가려야 함).
    학습 시에는 정답 시퀀스를 한 번에 입력으로 넣지만, 모델이 t+1 이후를 미리
    보면 안 되므로 이 마스크가 필요하다.

    Args:
        size: 시퀀스 길이 T.
        device: 결과 텐서가 놓일 device.

    Returns:
        `(1, 1, T, T)` bool 텐서. lower-triangular True (대각선 포함).
        attention score 와 broadcast 가능.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))[None, None]


def combine_decoder_masks(
    tgt_tokens: Tensor,
    pad_id: int = 0,
) -> Tensor:
    """디코더 self-attention 에 쓸 결합 마스크.

    look-ahead (미래 가림) AND padding (pad 위치 가림) 을 같이 적용해야
    디코더가 미래도 안 보고 pad 도 안 본다.

    Args:
        tgt_tokens: `(B, T_tgt)` 디코더 입력 토큰.
        pad_id: padding 토큰 id.

    Returns:
        `(B, 1, T_tgt, T_tgt)` bool 텐서. True = keep, False = mask out.
    """
    if tgt_tokens.dim() != 2:
        raise ValueError(
            f"tgt_tokens must be 2D (B, T), got shape {tuple(tgt_tokens.shape)}"
        )
    T = tgt_tokens.size(1)
    look_ahead = create_look_ahead_mask(T, device=tgt_tokens.device)  # (1, 1, T, T)
    padding = create_padding_mask(tgt_tokens, pad_id=pad_id)          # (B, 1, 1, T)
    return look_ahead & padding                                        # (B, 1, T, T)
