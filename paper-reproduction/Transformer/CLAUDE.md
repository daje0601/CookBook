# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 이 디렉터리의 목적

**"Attention Is All You Need"** (Vaswani et al., 2017) Transformer 논문의 재현 워크스페이스. 결과물은 세 갈래로 나뉩니다:

1. **`blog.md`** — Transformer를 처음부터 끝까지 설명하는 한국어 장문 블로그(현재 ~863줄). 단일 소스 오브 트루스 역할.
2. **논문 구현 코드** — PyTorch로 작성된 모듈 단위 재현. (`.py` / 패키지)
3. **`.ipynb` 튜토리얼** — 각 구성 요소(Positional Encoding, Scaled Dot-Product Attention, Multi-Head Attention, Padding/Look-ahead Mask, FFN, Encoder/Decoder Layer, 전체 Transformer)가 **어떻게 유도되는지**, **입출력 텐서 shape/값이 어떻게 변하는지**를 셀 단위로 확인할 수 있는 학습용 노트북.

세 가지는 같은 내용을 다른 각도로 보여주는 것이므로 **서로 일관성이 유지돼야 합니다** — 블로그 수식·표기, 코드 변수명, 노트북 출력 예시가 어긋나면 안 됩니다.

## 프레임워크: PyTorch

상위 `CookBook/` 모노레포는 PyTorch (`torch>=2.8.0`) 기반이며, 이 디렉터리도 **PyTorch로 통일**합니다. `blog.md`에 남아 있는 TensorFlow/Keras 스니펫(`tf.keras.layers.*`, functional API)은 그대로 두는 것이 아니라 **PyTorch로 포팅하면서 블로그도 함께 갱신**합니다. 새 TF 코드를 추가하지 마세요.

PyTorch 포팅 시 매핑 가이드:
- `tf.keras.layers.Dense` → `nn.Linear`
- `tf.keras.layers.LayerNormalization` → `nn.LayerNorm`
- `tf.keras.layers.Dropout` → `nn.Dropout`
- `tf.matmul`, `tf.transpose`, `tf.reshape` → `torch.matmul`, `.transpose` / `.permute`, `.reshape` / `.view`
- `tf.nn.softmax(..., axis=-1)` → `F.softmax(..., dim=-1)`
- `tf.keras.Input` + functional 구성 → `nn.Module` 서브클래스 (`__init__` / `forward`)
- masking: TF는 `+ (mask * -1e9)` 패턴 사용 → PyTorch는 `attn_scores.masked_fill(mask == 0, float('-inf'))` 권장

## 작업 환경

- 패키지 매니저: **`uv`** (lockfile은 `CookBook/uv.lock`, manifest는 `CookBook/pyproject.toml`)
- Python: `>=3.11`
- 실행은 항상 레포 루트에서 uv 경유: `uv run python …`, `uv run jupyter lab`, `uv run pytest …`
- 의존성 추가는 `uv add <pkg>` — `pyproject.toml`을 직접 손대지 말 것

이 디렉터리 자체에는 빌드/테스트/린트 설정이 **없습니다**. 사용자가 테스트를 요청하면 "아직 없습니다, 어떻게 셋업할까요?" 라고 솔직히 답하세요. 없는 명령을 지어내지 마세요.

## `blog.md` 섹션 구성 (구현 순서 기준)

블로그는 구현 순서와 거의 같은 순서로 전개됩니다. "블로그에서 X를 추출해서 구현/노트북화해 줘" 요청이 오면 이 순서대로 찾으세요. 뒤 섹션은 앞 섹션의 모듈을 조합하므로 **반드시 이 순서로 작업**해야 합니다:

1. 개요·등장 배경 / Transformer란 / 특징
2. 작동 순서 (end-to-end 데이터 흐름)
3. 모델 구조 (Encoder/Decoder 블록 구성)
4. 작동 원리 (구현의 본체):
   1. 하이퍼파라미터 (`num_layers`, `d_model`, `num_heads`, `dff`, `dropout`)
   2. Positional Encoding
   3. Scaled Dot-Product Attention
   4. Multi-Head Attention
   5. Padding Mask
   6. Position-wise FFN
   7. 잔차 연결 + Layer Normalization
   8. Look-ahead Mask
   9. Encoder-Decoder Attention
   10. `encoder_layer` / `encoder` / `decoder_layer` / `decoder` / `transformer` 조립
5. 연구 동향 (구현 대상 아님, 블로그용 컨텍스트)

## 튜토리얼 노트북 작성 규칙

노트북은 "동작하는 코드"가 아니라 **"이 코드가 왜 이렇게 나오는지"** 를 보여주는 학습 자료입니다. 따라서:

- **셀 단위로 입출력을 시각화**합니다. 새 텐서 연산을 도입할 때마다 작은 더미 텐서(예: `d_model=8`, `seq_len=4`, `num_heads=2`)로 한 번 호출하고 `print(x.shape)`, `print(x)` 로 결과를 보여주세요.
- 각 코드 셀 위에는 **마크다운 셀로 수식·의도·해당 블로그 섹션 링크**를 둡니다. 블로그의 한국어 설명 톤을 유지하세요.
- 노트북 한 개는 블로그의 한 하위 섹션(위 4-1 ~ 4-10 중 하나)에 1:1 대응시키는 것을 기본으로 합니다. 마지막에 "조립" 노트북에서 전체를 합칩니다.
- 재현성: 노트북 상단에 `torch.manual_seed(...)` 고정. 학습 루프를 돌리는 노트북이라면 작은 toy 데이터(예: 숫자 시퀀스 reverse)로 짧게 수렴을 보여주는 정도로 제한 — GPU/대형 코퍼스를 가정하지 마세요.

### `.ipynb` 파일 다룰 때 절대 깨면 안 되는 규칙

- 셀의 `source` 필드는 **반드시 문자열 리스트** (각 줄이 `\n`으로 끝나는). 단일 문자열로 평탄화되면 다른 도구가 셀을 글자 단위로 순회하며 망가집니다 (CookBook 내 다른 디렉터리에서 실제로 발생한 사고).
- 한글이 포함된 파일에 일괄 정규식 치환을 돌릴 때 `[^\x00-\x7f]+` 같은 광범위 패턴은 **한글까지 모두 삭제**합니다. 이모지 제거 등이 필요하면 문자 단위 판별 함수를 쓰고, 작업 후 한글 글자 수가 0이 아닌지 스폿 체크하세요.

## bkit 워크플로우 메타데이터

`docs/.pdca-status.json`, `docs/.bkit-memory.json` 은 bkit PDCA 워크플로우의 자체 상태 파일입니다. 손으로 수정하지 마세요 — bkit 스킬/명령(`/pdca …` 등)을 통해서만 갱신합니다.

## 언어

블로그·메모리·상위 튜토리얼 디렉터리가 모두 한국어로 작성돼 있습니다. `blog.md` 편집, 추출 코드의 docstring/주석, 노트북 마크다운 셀은 **한국어 기본**입니다. 사용자가 다른 언어를 요청할 때만 전환하세요.
