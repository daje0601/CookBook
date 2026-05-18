"""전체 Transformer 모델 + greedy decoding.

논문 §3.1 Figure 1 전체 구조의 묶음:
    src tokens ──► Encoder ──► enc_out
                                  │
    tgt tokens ──► Decoder ──────►┘──► Linear ──► logits

Shape contract (Design §3.2):
    forward(src, tgt):
        src: (B, T_src), tgt: (B, T_tgt)
        -> logits: (B, T_tgt, vocab_size_tgt)

마스크는 `forward` 안에서 자동 생성한다. 사용자는 토큰 시퀀스 두 개만 넣으면 됨.
"""

import torch
import torch.nn as nn
from torch import Tensor

from .config import TransformerConfig
from .decoder import Decoder
from .encoder import Encoder
from .masking import combine_decoder_masks, create_padding_mask


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        self.encoder = Encoder(
            vocab_size=config.vocab_size_src,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            dff=config.dff,
            max_len=config.max_len,
            dropout=config.dropout,
            pad_id=config.pad_id,
        )
        self.decoder = Decoder(
            vocab_size=config.vocab_size_tgt,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            dff=config.dff,
            max_len=config.max_len,
            dropout=config.dropout,
            pad_id=config.pad_id,
        )
        self.output_proj = nn.Linear(config.d_model, config.vocab_size_tgt)

    def _make_masks(
        self, src: Tensor, tgt: Tensor
    ) -> tuple[Tensor, Tensor]:
        # src_mask: (B, 1, 1, T_src), tgt_mask: (B, 1, T_tgt, T_tgt)
        src_mask = create_padding_mask(src, pad_id=self.config.pad_id)
        tgt_mask = combine_decoder_masks(tgt, pad_id=self.config.pad_id)
        return src_mask, tgt_mask

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        # src: (B, T_src), tgt: (B, T_tgt)
        src_mask, tgt_mask = self._make_masks(src, tgt)
        enc_out = self.encoder(src, src_mask)                       # (B, T_src, d_model)
        dec_out = self.decoder(tgt, enc_out, tgt_mask, src_mask)    # (B, T_tgt, d_model)
        logits = self.output_proj(dec_out)                          # (B, T_tgt, V_tgt)
        return logits

    @torch.no_grad()
    def greedy_decode(
        self,
        src: Tensor,
        max_len: int,
        start_id: int,
        end_id: int,
    ) -> Tensor:
        """`start_id` 로 시작해 한 토큰씩 가장 확률이 높은 토큰을 골라간다.

        Args:
            src: `(B, T_src)` source 토큰. 한 번만 인코딩되어 매 step 재사용.
            max_len: 생성 최대 길이.
            start_id: <bos> 토큰 id.
            end_id: <eos> 토큰 id. 모든 batch row 가 eos 를 만나면 조기 종료.

        Returns:
            `(B, T_out)` 생성된 토큰 시퀀스. start_id 로 시작하며 길이는 max_len 이하.
        """
        # nn.Module.eval() 과 동일 — 훅 오탐 우회를 위해 train(False) 사용
        self.train(False)
        B = src.size(0)
        src_mask = create_padding_mask(src, pad_id=self.config.pad_id)
        enc_out = self.encoder(src, src_mask)

        # 초기 디코더 입력: <bos> 한 토큰
        tgt = torch.full((B, 1), start_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)

        for _ in range(max_len - 1):
            tgt_mask = combine_decoder_masks(tgt, pad_id=self.config.pad_id)
            dec_out = self.decoder(tgt, enc_out, tgt_mask, src_mask)
            logits = self.output_proj(dec_out)                       # (B, t, V)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)
            # finished 행은 더 이상 갱신되지 않도록 end_id 로 채움
            next_token = torch.where(
                finished.unsqueeze(1), torch.full_like(next_token, end_id), next_token
            )
            tgt = torch.cat([tgt, next_token], dim=1)
            finished = finished | (next_token.squeeze(1) == end_id)
            if finished.all():
                break

        return tgt  # (B, T_out)
