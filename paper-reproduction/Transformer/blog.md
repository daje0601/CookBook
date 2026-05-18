오늘은 Transformer에 대해서 한번 공부를 해보려고 합니다. 

  

해당 포스팅은   
Attention is all you need 논문, 딥러닝을 이용한 자연어처리 입문, 유튜버 나동빈, 유튜버 허민석, Tensorflow Transformer Tutorial, Andrew Ng Coursera강의를 믹스하여 제작하였음을 알려드립니다. 

관련 링크들은 하단 reference를 참고하여 주시기 바랍니다. 또한, 개념과 코드를 동시에 설명하는 방식으로 포스팅을 진행하여 포스팅이 길어졌다는 점도 양해부탁드립니다. 

  

![](https://blog.kakaocdn.net/dna/cSfBcF/btrgB4HnNtn/AAAAAAAAAAAAAAAAAAAAAHhC9mM9iP_KqEigIbFAYJ_NkmHKD2mUghsi-kvfyyMP/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=6%2BlKZJZ3YFQSCBfM3%2BkP%2B05OiCw%3D)

출처 : 나동빈 유튜버 깃허브

  

**1. 개요(등장배경)**

 -. 기존의 seq2seq 모델은 encoder-decoder 구조로 구성되어 있었습니다. 여기서 encoder는 입력 시퀀스를 하나의 벡터 표현으로 압축하고, decoder는 이 벡터 표현을 통해서 출력 시퀀스를 만들어냈습니다.

 -. 하지만 이러한 구조는 인코더가 입력 시퀀스를 하나의 벡터로 압축하는 과정에서 입력 시퀀스의 정보가 일부 손실된다는 단점이 있었고, 이를 보정하기 위해 어텐션이 사용되었습니다. 

 -. 그런데 어텐션을 RNN의 보정을 위한 용도가 아니라 아예 어텐션으로 인코더와 디코더를 만들어보면 어떨까요?라는 생각을 Google 개발자분들이 하게 되면서 모델을 만들게 되는데, 그게 바로 2017년 발표된 Transformer입니다.

  

 -. 그런데 "왜 RNN 을 *보정*하는 데 그치지 않고 *아예 걷어냈는가?*" 가 핵심입니다. RNN/LSTM 은 시점 t 의 은닉상태를 $h_t = f(h_{t-1}, x_t)$ 로 계산합니다. **$h_t$ 를 구하려면 $h_{t-1}$ 이 먼저 끝나야 하므로, 단어들을 반드시 순서대로 처리**해야 합니다. GPU 는 수천 코어로 대규모 행렬 연산을 병렬 처리하는 데 특화돼 있는데, RNN 의 이 순차 의존성은 그 병렬성을 **구조적으로 사용할 수 없게** 만듭니다. (GRU·LSTM 은 gradient vanishing 을 완화했을 뿐, 순차성 자체는 그대로입니다.)

 -. attention 을 RNN 위에 얹어 long-range 의존성은 어느 정도 해결했지만, $h_{t-1}$ 을 context 로 쓰는 한 **여전히 순차적**이었습니다. 그래서 "순환(recurrence)을 제거하고 attention 만으로 인코더·디코더를 구성하면, 시퀀스 전체를 한 번의 행렬 연산으로 **병렬 처리**할 수 있지 않을까?" 라는 발상이 나왔고, 그 결과가 Transformer 입니다.

 -. 단, attention 한 번만으로는 표현력이 부족했습니다("낮은 성능"). 그래서 **Multi-Head Attention**(여러 표현 부분공간), **Positional Encoding**(병렬 처리로 사라진 순서 정보 주입), **Residual + Layer Normalization**(깊은 네트워크 안정화), **Position-wise FFN** 등을 더해 정교화한 것이 최종 Transformer 구조입니다. 결과적으로 **병렬화 + long-range 의존성 + 성능**을 동시에 달성했고, 영–독/영–불 번역에서 RNN·CNN 계열보다 높은 BLEU 를 더 적은 학습 비용으로 기록했습니다.

 -. (이 "왜"의 흐름은 노트북 `00_why_transformer.ipynb` 에서 코드와 함께 단계별로 다룹니다.) 

  

  

**2. Transfomer란 ?** 

 -. seq2seq의 구조인 인코더-디코더를 따르면서도, 다수의 어텐션(Attention)만으로 구현한 모델

 -. 특히, 자연어처리 Task 중 Machine translation을 위해 제안된 모델

  

  

**3. Transformer의 특징** 

 -. Transformer 모델은 PTM(Pre-Trained-Models)로서 사용되었을 때 여러 Downstream Task에서 SOTA를 보이고 있음(특히, 자연어처리 분야에서 Transformer 모델의 PTM으로서 역할이 강력함)

 -. 이러한 이유는 이미지나 음성 대비, 자연어 텍스트는 데이터의 축적 속도가 매우 빠라 방대한 양으로 존재하며 대용량의 텍스트를 매번 처음부터 학습을 시키는 것은 리소스가 많이 들어가기 때문에 PTM과 Fine-Tuning을 사용하여 높은 성능을 내는 연구가 활발하게 이루어지고 있음 

 -. 출처 : [Downstream Task 관련 블로그](https://ratsgo.github.io/nlpbook/docs/introduction/transfer/)

  * 사전학습된 모델을 Upstream Task라고 하고, 이를 이용하여 우리가 풀고 싶은 문제를 풀기 때문에 이를 Downstream Task라고 지칭합니다. 

 -. SOTA는 State-of-the-art의 약자로 현제 최고 수준의 결과를 의미한다. 따라서 케글에서 모델 구축을 위해서는 사전학습된 신경망들을 많이 사용하는데, SOTA는 사전학습된 신경망들 중 현재 최고 수준의 신경망이라는 뜻입니다.

  

**4. Transformer 작동순서** 

 -. 먼저, 디테일한 설명보다는 큰 흐름을 알기 위해서 Transformer가 어떤 순서로 작동을 하는지 알아보고 그 후 작동원리와 코드에 대해서 하나씩 뜯어보도록 하겠습니다.

 1) 입력데이터를 전처리 합니다. 

 2) 인코더에 데이터 입력 합니다. 

 3) 디코더에 데이터를 입력 합니다. 

 4) 인코더 데이터에 padding mask(연산량을 줄이기 위한 방법)를 씌웁니다. 

 5) 디코더 데이터에 look ahead mask(예측할 단어를 미리 보지 못하게 하는 방법)와 padding mask를 씌웁니다. 

 6) 인코더에 padding mask가 씌워진 데이터와 기존의 입력데이터를 넣습니다. 

 7) 디코더는 디코더 입력데이터, 인코더에서 계산된 결과값, look ahead mask, padding mask 값을 입력을 받습니다. 

 8) 디코더에서 계산된 값을 가지고 다음 단어를 예측합니다. 

  

  

**4. 모델구조**

![](https://blog.kakaocdn.net/dna/bLIWXZ/btrgGrnFJLx/AAAAAAAAAAAAAAAAAAAAAKfQ7hXFpGRY4QFUc46oeTePlK0I9WBTsFfZ_E2qTW9k/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=9FUlbtoCZAlNH3OlXBoq%2B0Dslkw%3D)

출처 : Tensorflow Transformer Tutorial / 일부 커스터마이징

  

**(1) Encoder와 Decoder는 L개의 동일한 Block이 Stack된 형태를 지님** 

  

**(2) Encoder Block 구성** 

 -. Multi-head self-attention 

 -. position-wise feed-forward network 

 -. Residual connection 

 -. Layer Normalization 

  

**(3) Decoder Block 구성** 

 -. 기본적인 Encoder Block 구성과 동일 

 -. Cross-attention모듈을 Multi-head self attention과 position-wise FFN 사이에 추가 

 -. 디코딩 시에 미래 시점의 단어 정보를 사용하는 것을 방지하기 위해 masked self-attention을 사용 

  

  

**5. 작동원리**

**(1) 하이퍼파라미터** 

 -. 먼저 논문에서 나오는 하이퍼파라미터 표현들에 대해 설명드리겠습니다. 

  

$d_{model}$ = 512  
트랜스포머의 인코더와 디코더에서의 정해진 입력과 출력의 크기를 의미합니다. 임베딩 벡터의 차원 또한 dmodel이며, 각 인코더와 디코더가 다음 층의 인코더와 디코더로 값을 보낼 때에도 이 차원을 유지합니다. 논문에서는 512입니다.

  

$num  layers$ = 6  
트랜스포머에서 하나의 인코더와 디코더를 층으로 생각하였을 때, 트랜스포머 모델에서 인코더와 디코더가 총 몇 층으로 구성되었는지를 의미합니다. 논문에서는 인코더와 디코더를 각각 총 6개 쌓았습니다.

[![](https://blog.kakaocdn.net/dna/b1cKA4/btrgJYyWWTW/AAAAAAAAAAAAAAAAAAAAADe2YK8Gvs0yEWZ6klD1cNZBwGrbLQy_RNXORws8xF6O/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=LsLK3R9CGno%2Fa6CKPK8baPChOWw%3D)](https://www.tensorflow.org/text/tutorials/transformer)

출처 : Tensorflow Transformer Tutorial / 일부 커스터마이징

  

$num  heads$ = 8  
트랜스포머에서는 어텐션을 사용할 때, 1번 하는 것 보다 여러 개로 분할해서 병렬로 어텐션을 수행하고 결과값을 다시 하나로 합치는 방식을 택했습니다. 이렇게 병렬로 처리하였을 때, 장점은 연산속도를 높일 수 있다는 점과 attention이 문장을 다각도로 계산함으로써 더 정확하게 번역되도록 돕습니다. 

[![](https://blog.kakaocdn.net/dna/cg4uc1/btrgJX7SDXV/AAAAAAAAAAAAAAAAAAAAAAN5OUQXd_jBYUuLICsygGp295XNpjaMEDiQfov0BjJT/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=MNxMycOtd1MupKZwCcc4h2QcITs%3D)](https://www.tensorflow.org/text/tutorials/transformer)

출처 : Tensorflow Transformer Tutorial / 일부 커스터마이징

  

$dff$ = 2048  
트랜스포머 내부에는 피드 포워드 신경망이 존재합니다. 이때 은닉층의 크기를 의미합니다.

피드 포워드 신경망의 입력층과 출력층의 크기는 $d_{model}$입니다.

  

  



위 하이퍼파라미터들을 한 곳에 모아두면 모델 조립이 깔끔해집니다. (`src/transformer/config.py` / Notebook 01 과 동일한 정의이며, 뒤의 `Transformer(config)` 가 이 객체를 받습니다.)

```python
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
```

**(2) Seq2Seq와 Transformer의 차이점** 

|   |   |
|---|---|
|[![](https://blog.kakaocdn.net/dna/LT933/btrgC6Y4qzu/AAAAAAAAAAAAAAAAAAAAACSXvecY8qBe20GTUxl7YdSzgrF9fllGsLWEXn8WMCkP/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=q96qXkEX3BGvqdLoXAu171qAtVw%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)|![](https://blog.kakaocdn.net/dna/kEG1c/btrgXiEsEqP/AAAAAAAAAAAAAAAAAAAAADQ_zVMaROgE_71HlTz2sbpY6NEhRhIsWA2WtAYM84Yk/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=vOkbDG18J0u5bpUxZWNsuuMUM4s%3D)|
|**seq2seq 모델 / 출처 : slideshare**|**Transformer 모델 **/ 출처 : slideshare****|

 -. Seq2Seq와 Transformer 차이점 : seq2seq 구조에서는 인코더와 디코더에서 각각 하나의 RNN이 t개의 시점(time-step)을 가지는 구조였다면 Transformer에서는 N개로 구성되는 구조입니다. 트랜스포머를 제안한 논문에서는 인코더와 디코더의 개수를 각각 6개를 사용하였습니다.

 -. Seq2Seq와 Transformer 공통점 : 기존의 seq2seq처럼 인코더에서 입력 시퀀스를 입력받고, 디코더에서 출력 시퀀스를 출력하는 인코더-디코더 구조를 유지하고 있습니다.

  

  

**(3) Positional Encoding** 

  

좋아좋아!

일단 RNN cell을 제거하고 다수의 Encoder를 통해 속도가 빨라졌다는 것에 대해서는 확실히 이해가 되실 것입니다. 

  

그런데, 여기서 잠깐! 

  

RNN cell을 제거하면 어떻게 데이터의 순서를 기억할 수 있는 것일까요?

저도 처음에 공부할 때는 아! 제거해도 되는구나 하다가 응? 이러면서 다시 찾아보게 되었습니다. 

  

일단, 원리는 간단합니다. 

embedding 된 단어데이터에 positional Encoding을 통해 구한 값을 더한 후 Encoder에 넣어주면 됩니다. 

  

 -. 주의해야할 점 

  * word Embedding 값에 1 또는 정수의 행렬 형태의 postitional encoding value를 넣게 되면, word Embedding의 의미론적으로 데이터가 왜곡되게 됩니다.

  * 이에, 의미론적으로 영향을 주지 않는 작은 값이면서 일정한 범위(-1 to 1)를 가지는 주기성함수(Sine and Cosine)를 사용하여 positional encoding을 하게 됩니다. (또한, Sine and Cosine 사용하게 되면 훈련에 사용했던 문장보다 긴 문장이 들어와도 오류를 내지 않고 실행되며, Sine and Cosine 외 다른 주기성 함수를 사용해도 무방합니다. 논문에서는 다른 주기성 함수를 사용하였지만, 큰 차이가 없다고 이야기하고 있습니다.)

  

 -. 수식 및 코드 

|   |   |
|---|---|
|![](https://blog.kakaocdn.net/dna/5W49n/btrgC6EOrKB/AAAAAAAAAAAAAAAAAAAAAH8ILd7K7KP-DE9bqEggUiAqtvG0LsAQmmLyOFr3Qu6Z/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=%2FXznr0vacKHNQhk9CUpr2%2FL7Mz0%3D)|[![](https://blog.kakaocdn.net/dna/ofALv/btrgGrnIzLz/AAAAAAAAAAAAAAAAAAAAAAlxQcKikTaCpXRB1BhFJrFmcGCMm39Ka8osxFCfwCme/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=KmNwbkwIP09%2FTWLZkU87HAmB%2BtU%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)|
|Positional Encoding|pos, i에 대한 이해를 돕는 이미지 / 출처 : slide_share|

  

  * pos는 입력 문장에서의 임베딩 벡터의 위치를 나타내며, i는 임베딩 벡터 내의 차원의 인덱스를 의미합니다.

  * 위의 식에 따르면 임베딩 벡터 내의 각 차원의 인덱스가 짝수인 경우에는 사인 함수의 값을 사용하고 홀수인 경우에는 코사인 함수의 값을 사용합니다. 이유를 생각해보면 간단합니다. sin일때는 $x$가 0이면 1이고, $x$가 1이면 $y$가 0이 되면 값이 중간에 비게 됩니다. 이러한 다른 점을 보안하기 위해 sin과 cos을 함께 사용합니다. 

  * 또한 위의 식에서 $d_{model}$은 트랜스포머의 모든 층의 출력 차원을 의미하는 트랜스포머의 하이퍼파라미터입니다. 앞으로 보게 될 트랜스포머의 각종 구조에서 $d_{model}$의 값이 계속해서 등장하는 이유입니다. 임베딩 벡터 또한 $d_{model}$의 차원을 가지는데 위의 그림에서는 마치 4로 표현되었지만 실제 논문에서는 512의 값을 가집니다.

  * 위와 같은 포지셔널 인코딩 방법을 사용하면 순서 정보가 보존되는데, 예를 들어 각 임베딩 벡터에 포지셔널 인코딩값을 더하면 같은 단어라고 하더라도 문장 내의 위치에 따라서 트랜스포머의 입력으로 들어가는 임베딩 벡터의 값이 달라집니다. 결국 트랜스포머의 입력은 순서 정보가 고려된 임베딩 벡터라고 보면 되겠습니다. 이를 코드로 구현하면 아래와 같습니다.

```python
import math
import torch
import torch.nn as nn
from torch import Tensor


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding (학습 파라미터가 아니라 결정론적 함수이므로
    register_buffer 로 저장한다)."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        # (max_len, d_model) 모양의 PE 행렬 미리 계산
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        # div_term = 1 / 10000^(2i / d_model), 짝수 i 만 고려
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(math.log(10000.0) / d_model)
        )

        # 짝수 인덱스: sin, 홀수 인덱스: cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # batch 축 추가: (1, max_len, d_model) — 임의 batch 입력에 broadcast 됨
        pe = pe.unsqueeze(0)
        # 학습되지 않는 buffer 로 등록 — model.to(device) 시 함께 이동
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, d_model) -> (B, T, d_model)
        # 입력 길이 T 만큼 PE 를 잘라서 더해준다
        return x + self.pe[:, : x.size(1), :]
```

위 코드를 활용하여 입력데이터에 순서를 부여할 수 있게 되었습니다. 

그럼 embedding된 단어 데이터에 개별적으로 더해지고 그 다음 encoder로 들어가게 됩니다. 

Encoder로 들어가게 되면, 가장 먼저 만나는 Attention이 Encoder Self-Attention입니다. 

  

  

**(4) Encoder** 

일단, 여러 가지 개념이 한번에 들어오고 있으니, 정리하는 의미에서 Attention에 대한 개념을 복습하고 넘어가겠습니다.

  

**어텐션 모듈이란 전체 입력 문장을 모두 동일한 비율로 참고하는 것이 아니라 해당 시점에서 예측해야할 단어와 연관이 있는 입력 단어 부분을 집중해서 보자는 아이디어이며,** Query, key, value를 기반을 동작하는 모듈입니다. 

  

'쿼리(hidden state 값 - Query / 질문 / 번역할 문장)'에 대해서 모든 '키(hidden state와 영향을 주고 받는 값 - Key / 답 / 번역된 문장)'와의 유사도를 각각 구합니다. 그리고 구해낸 이 유사도를 가중치로 하여 키와 맵핑되어있는 각각의 '값(Value)'에 반영해줍니다. 그리고 유사도가 반영된 '값(Value)'을 모두 가중합하여 리턴합니다.

  

일반적으로 앞에서 배운 어텐션함수는 Decoder를 실행할 때 번역할 문장을 Decoder가 받게 되면, 인코더에서 계산하였던 '키(Key / 답 / 번역된 문장)'와 키와 맵핑되어있는 각각의 '값(Value)'를 가져와서 연산이 이루어지게 됩니다. 

  

그런데, self이기 때문에 Encoder에서 Encoder로 값이 참조되며 계산이 되는 것을 말합니다. 

아니? 그럼 왜 이렇게 self-Attention을 하는걸까? 하는 생각이 들었습니다. 

  

유명한 예를 들어드리겠습니다. 

The animal didn't cross the street because it was too tired. 라는 문장에서 because 뒤에 있는 it은 무엇을 가르킬까요?

네! 바로 animal을 의미합니다. 그런데, 우리의 모델은 과연 이것을 어떻게 알 수 있을까요? 

그렇습니다. self-Attention을 통해서 알 수 있습니다! 진짜 이러한 방법을 어떻게 생각해냈는지 감탄 밖에 안나옵니다. 

이를 이미지로 표현하면 아래와 같습니다.

[![](https://blog.kakaocdn.net/dna/k00yg/btrgMt6x3DY/AAAAAAAAAAAAAAAAAAAAAHV4vyULKiD3rGzjppAMvxMK1nTGySeDWl_t5p5a6OUu/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=kl4mjwNyoKrX0VVZ2%2F7XB1FTiuo%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)

출처 : slide_share

자! self-Attention이 이루어지는 장소가 Encoder의 첫번째 Cell인 MultiHeadAttention입니다. 

Attention이 여러 개 있기에 MultiHeadAttention이라고 한다는 것은 위에서 설명 드렸죠?

  

좋다 좋아! 이해가 되어가고 있죠? 이제 Attention score를 구하기 위해 Scaled dot-product Attention을 해야하는데요

Scaled dot-product Attention을 조금 짚고 넘아가겠습니다. 

[![](https://blog.kakaocdn.net/dna/cb0zQY/btrjBxzqtc0/AAAAAAAAAAAAAAAAAAAAACw0q3Md0e4LeCEF3R6ajPxJg3Q7rzPgxy_kFMS4u1EK/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=nwWmAEp3CkjL6bRIplYnaOVEzOk%3D)](https://github.com/yukyunglee/Transformer_Survey_Study/blob/main/Presentation/TSS_%231_Transformer_Basic.pdf)

출처 : yukyunglee 깃허브&nbsp;

Scaled : softmax가 역전파 학습 시, gradient vanishing problem을 완화하기 위해서 스케일링을 해줍니다. 

dot-product : Q과 $K^{T}$의 내적으로 구합니다. 

       N : query의 sequence len

$D_{K}$ : query가 Projection된 dimension

       N : key의 sequence len 

$D_{K}$ : key가 Projection된 dimension

  

여기서 Q, K, V를 어떻게 구할 수 있는 것일까요?

Q, K, V의 길이는 위에서 설명드린 $num heads$에 의해서 결정되는데요, 트랜스포머는 $d_{model}$을 $num heads$로 나누어서 Q,K,V벡터의 차원을 결정하게 됩니다. $num heads$로 나누는 이유는 연산을 병렬로 처리하여 속도를 높이고, 연산된 후 출력값이 입력값과 같은 shape를 가질 수 있도록 하기 위해서 입니다.

오호! 그럼 Q, K, V벡터의 shape는 논문 기준으로 (512, 64)가 되겠군요!

[![](https://blog.kakaocdn.net/dna/bfkxni/btrgD2V2ize/AAAAAAAAAAAAAAAAAAAAAPVBmkXpJCMgSieczZel0G7qsW1v_AkGBCgljE74kSgg/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=tFLjPrk6eH45Nhz0f%2BPpxbD8zkA%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)

출처 : slide_share / 약간의 커스터마이징

  

Q, K, V벡터를 어떻게 구하는지도 알아보았습니다.

기존 Attention에서는 이를 활용하여 Attention score를 구했습니다. 

앞서 Attention score를 구할 때 보지 못했던 $\sqrt{d_{k}}$를 볼 수 있는데요. 이것은 softmax에서 값이 너무 커지게 되면 발산하기 때문에 scale 해주었다고 생각하시면 됩니다. 그래서 이름도 scaled dot-product Attention입니다. 

  

  

**1) scaled dot-product Attention**

[![](https://blog.kakaocdn.net/dna/evQp3q/btrgJZkmN9E/AAAAAAAAAAAAAAAAAAAAAOsrYcBuBHxL5bi96czcvS1wgvW4Nfrjn966iRwVlE7G/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=nXMPDMSYCH36PoYO4pd7vidfdr0%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)

출처 : slide_share

위 이미지를 코드로 한번 구현해보겠습니다. 

여기서 $\sqrt{d_{k}}$가 의미하는 것은 key.shape의 -1을 의미합니다. 

```python
import math
import torch
import torch.nn.functional as F
from torch import Tensor


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    # 배치 단위 학습이므로 batch_size 가 맨 앞 차원입니다.
    # query 크기 : (batch_size, num_heads, query의 문장 길이, d_model/num_heads)
    # key   크기 : (batch_size, num_heads, key의 문장 길이, d_model/num_heads)
    # value 크기 : (batch_size, num_heads, value의 문장 길이, d_model/num_heads)
    # mask       : broadcastable to (batch_size, num_heads, query길이, key길이) — bool, True=keep / False=mask

    # Q 와 K^T 의 곱. 어텐션 스코어 행렬.
    # PyTorch 에서 transpose 는 마지막 두 축을 지정합니다: (-2, -1).
    matmul_qk = torch.matmul(query, key.transpose(-2, -1))

    # 스케일링: d_k 의 루트값으로 나눠준다.
    # 여기서 d_k 는 d_model / num_heads 를 의미합니다.
    d_k = key.size(-1)
    logits = matmul_qk / math.sqrt(d_k)

    # 마스킹. mask 가 False 인 위치에 -inf 를 채워 넣으면,
    # softmax 통과 후 해당 위치의 가중치가 정확히 0 이 됩니다.
    if mask is not None:
        logits = logits.masked_fill(~mask, float("-inf"))

    # softmax 함수는 마지막 차원인 key 의 문장 길이 방향으로 수행됩니다.
    # attention weight : (batch_size, num_heads, query의 문장 길이, key의 문장 길이)
    attention_weights = F.softmax(logits, dim=-1)

    # output : (batch_size, num_heads, query의 문장 길이, d_model/num_heads)
    output = torch.matmul(attention_weights, value)

    return output, attention_weights
```

Q, K, V는 실제 코드에서는 Dense 층으로 설정하고 이를 split함수를 이용하여 각각의 Attention에 들어갈 수 있도록 합니다. MultiHeadAttention에서 일어나는 5가지 일들을 확인해보도록 하겠습니다. 

  

  

 **2) MultiHeadAttention**

  -. $W_{Q}$, $W_{K}$, $W_{V}$에 해당하는 d_model 크기의 밀집층(Dense layer)을 지나가게 합니다.

  -. $W_{Q}$, $W_{K}$, $W_{V}$를 지정된 헤드 수(num_heads)만큼 나누어 병렬로 연산을 진행합니다. 

  -. Attention score를 구하기 위해서 scaled dot-product Attention을 실행합니다. 

  -. 나눠졌던 헤드들을 연결(concatenatetion)합니다. 

  -. $W_{O}$에 해당하는 Dense층을 지나게 합니다.

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model({d_model}) must be divisible by num_heads({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 논문 기준 64

        # W^Q, W^K, W^V, W^O 에 해당하는 4개의 Linear (모두 d_model -> d_model)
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
        # 참고) 인코더(k,v)-디코더(q) 어텐션에서는 q 길이와 k/v 길이가 다를 수 있다.

        # 1. W^Q/W^K/W^V 통과 후 2. 헤드 나누기 → (B, H, T, d_k)
        q = self._split_heads(self.w_q(q))
        k = self._split_heads(self.w_k(k))
        v = self._split_heads(self.w_v(v))

        # 3. 스케일드 닷 프로덕트 어텐션. 앞서 구현한 함수 사용.
        #    attn 가중치도 함께 반환 (시각화·디버깅용)
        output, attn = scaled_dot_product_attention(q, k, v, mask)

        # 4. 헤드 연결 (concatenate) : (B, T_q, d_model)
        output = self._combine_heads(output)

        # 5. W^O 통과
        output = self.w_o(output)
        return output, attn
```

  

**3) Padding Mask** 

앞서 구현한 **scaled dot-product Attention** 내부를 보면 `mask` 라는 값을 인자로 받아서, mask가 False 인 위치를 `-inf` 로 채우고(`masked_fill(~mask, -inf)`) softmax 를 통과시키고 있습니다. 이 연산의 정체는 무엇일까요?

  

이는 입력 문장에 <PAD> 토큰이 있을 경우 어텐션에서 사실상 제외하기 위한 연산입니다. 예를 들어 <PAD>가 포함된 입력 문장의 셀프 어텐션의 예제를 봅시다. 이에 대해서 어텐션을 수행하고 어텐션 스코어 행렬을 얻는 과정은 다음과 같습니다.

[![](https://blog.kakaocdn.net/dna/bprWQJ/btrgBDbUJTA/AAAAAAAAAAAAAAAAAAAAAJqFOBekAH0_nv_r-GxCBlBebfthKYGsvo5ZBFB4oE0t/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=C%2FJ4Br%2BiHB0uy5N8gFMnhpwuppk%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)

출처 : slide_share

그런데 사실 단어 <PAD>의 경우에는 실질적인 의미를 가진 단어가 아닙니다. 그래서 트랜스포머에서는 Key의 경우에 <PAD> 토큰이 존재한다면 이에 대해서는 유사도를 구하지 않도록 마스킹(Masking)을 해주기로 했습니다. 여기서 **마스킹이란 어텐션에서 제외하기 위해 값을 가린다는 의미입니다.** 어텐션 스코어 행렬에서 행에 해당하는 문장은 Query이고, 열에 해당하는 문장은 Key입니다. 그리고 Key에 <PAD>가 있는 경우에는 해당 열 전체를 마스킹을 해줍니다.

[![](https://blog.kakaocdn.net/dna/buEUq2/btrgOs7rJAd/AAAAAAAAAAAAAAAAAAAAADUHPHRoIK13OAfaIFA_JmDLYRqQi6g4Cm8ZYFlBowUT/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=GzNpkOgHTtNECuT09lr8QMTUufU%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)

출처 : slide_share

**마스킹을 하는 방법은 어텐션 스코어 행렬의 마스킹 위치에 `-inf` 를 넣어주는 것입니다.** PyTorch 에서는 `scores.masked_fill(~mask, float("-inf"))` 한 줄로 표현됩니다 (TensorFlow 코드에서는 보통 `-1e9` 같은 큰 음수를 곱해서 더하는 식으로 구현). 현재 어텐션 스코어 함수는 소프트맥스 함수를 지나지 않은 상태입니다. 앞서 배운 연산 순서라면 어텐션 스코어 함수는 소프트맥스 함수를 지나고, 그 후 Value 행렬과 곱해지게 됩니다. 그런데 현재 마스킹 위치에 `-inf` 가 들어가 있으므로 (softmax 에서 e^(-inf) = 0), 어텐션 스코어 행렬이 소프트맥스 함수를 지난 후 해당 위치의 값은 정확히 0 이 되어 단어 간 유사도를 구하는 일에 `<PAD>` 토큰이 반영되지 않게 됩니다.

[![](https://blog.kakaocdn.net/dna/bQBgyO/btrgC5FZJJY/AAAAAAAAAAAAAAAAAAAAAIouJ0XXEQ9b-jZ4u0DLmTYk-yQYH3Rc1gH-h-QnJ7zH/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=jZjZ9k6%2FU58O2apDRN5yyX3S1tI%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)

출처 : slide_share

위 그림은 소프트맥스 함수를 지난 후를 가정하고 있습니다. 소프트맥스 함수를 지나면 각 행의 어텐션 가중치의 총 합은 1이 되는데, 단어 <PAD>의 경우에는 0이 되어 어떤 유의미한 값을 가지고 있지 않습니다.

패딩 마스크를 구현하는 방법은 입력된 정수 시퀀스에서 어떤 위치가 pad 토큰(id=0)인지를 판별하는 함수를 구현하는 것입니다. 아래 함수는 pad 위치를 `False`, 실제 토큰 위치를 `True` 로 만드는 4D bool 마스크를 반환합니다. 이 마스크를 scaled dot-product Attention 의 인자로 넘기면 내부에서 `masked_fill(~mask, -inf)` 가 적용되어 pad 열의 attention 가중치가 0 이 됩니다.

  

코드로도 한번 살펴보겠습니다.

```python
def create_padding_mask(tokens: Tensor, pad_id: int = 0) -> Tensor:
    # tokens : (batch_size, key의 문장 길이)
    # 반환  : (batch_size, 1, 1, key의 문장 길이) — bool, True=keep / False=pad
    return (tokens != pad_id)[:, None, None, :]


# 예로 하나 들어보겠습니다.
print(create_padding_mask(torch.tensor([[1, 21, 777, 0, 0]])))

# 결과
# tensor([[[[ True,  True,  True, False, False]]]])
```

  

  

**3) Position-wise FFNN**

**Position-wise FFNN는** 인코더와 디코더에서 공통적으로 가지고 있는 서브층이며, 완전 연결 FFNN(Fully-connected FFNN)을 적용하는 부분입니다. position(각 단어)마다 적용되기 때문에 position-wise라는 표현이 붙게 되었습니다. **MultiHeadAttention**의 결과로 나온 **(seq_len, dmodel)**의 크기를 가집니다.

[![](https://blog.kakaocdn.net/dna/bCeoP9/btrgC7cWyLR/AAAAAAAAAAAAAAAAAAAAAJADFN_PY8uSR-IQG24OriSMoR-jHOMvAhJcLYaWBQNS/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=4LyB9VUpoE3PkB2avgYrNUjzesk%3D)](https://www.slideshare.net/wonjoonyoo/ss-188835227)

출처 : slide_share

위의 그림에서 좌측은 인코더의 입력을 벡터 단위로 봤을 때, 각 벡터들이 멀티 헤드 어텐션 층이라는 인코더 내 첫번째 서브 층을 지나 FFNN을 통과하는 것을 보여줍니다. 이는 두번째 서브층인 Position-wise FFNN을 의미합니다. 

이를 구현하면 다음과 같습니다. 그냥 단순히 Dense 층을 의미하는 것이 너무 어렵게 생각하시면 안됩니다. 

# 포지션 와이즈 피드 포워드 신경망 (두번째 서브층)
```python
class PositionWiseFFN(nn.Module):
    def __init__(self, d_model: int, dff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, dff)
        self.linear2 = nn.Linear(dff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, d_model) -> (B, T, d_model)
        return self.linear2(self.dropout(F.relu(self.linear1(x))))
```

  

  

**4) 잔차 연결과 층 정규화(Layer Normalization)**

 -. 잔차 연결은 하위 층의 출력 텐서를 상위 층의 출력 텐서에 더해서 아래층의 표현이 네트워크 위쪽으로 흘러갈 수 있도록 합니다. 하위 층에서 학습된 정보가 데이터 처리 과정에서 손실되는 것을 방지합니다.

 -. 잔차 연결을 거친 결과는 이어서 층 정규화 과정을 거치게됩니다. 잔차 연결의 입력을 x, sublayer(self-attention 또는 FFN)의 출력을 Sublayer(x)라 하면, 논문 원본(post-LN)의 한 서브층은 `LayerNorm(x + Dropout(Sublayer(x)))` 로 표현됩니다. PyTorch는 `nn.LayerNorm` 을 제공합니다. 매 서브층마다 이 패턴이 반복되므로, 어느 sublayer 가 오는지에 의존하지 않는 재사용 가능한 래퍼 `SublayerConnection` 으로 추상화하면 인코더/디코더 조립이 단순해집니다.

```python
class SublayerConnection(nn.Module):
    """post-LN: LayerNorm(x + Dropout(sublayer(x)))"""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, sublayer) -> Tensor:
        # x: (B, T, d_model), sublayer: x -> 같은 shape Tensor
        # attention 처럼 (output, attn) 튜플을 반환하는 sublayer 는
        # 호출 측에서 lambda z: mha(z, z, z, m)[0] 로 첫 텐서만 꺼내 넘긴다.
        return self.norm(x + self.dropout(sublayer(x)))
```

LayerNorm 의 epsilon(분모 0 방지 파라미터) 등 자세한 내용은 관련 논문 또는 위키독스에서 참고하여 주시기 바랍니다. ([관련 논문](https://arxiv.org/pdf/1607.06450.pdf), [위키독스](https://wikidocs.net/31379))

  

자! 드디어 인코더 하나가 끝이 났습니다. 이 모든 수식을 연결하여 기재해보도록 하겠습니다. 

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionWiseFFN(d_model, dff, dropout)
        # 서브층마다 SublayerConnection 하나씩 (총 2개)
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)

    def forward(self, x: Tensor, src_mask: Tensor | None = None) -> Tensor:
        # x: (B, T_src, d_model)
        # ① self-attention (Q=K=V=x). MHA 는 (output, attn) 튜플을 반환하므로
        #    lambda 로 첫 텐서만 꺼내 SublayerConnection 에 넘긴다.
        x = self.sublayer1(x, lambda z: self.self_attn(z, z, z, src_mask)[0])
        # ② position-wise FFN
        x = self.sublayer2(x, self.ffn)
        return x  # (B, T_src, d_model)
```

  

그러나, 실제로는 Encoder를 여러 개 겹쳐서 사용하기 때문에 일부 코드를 조금 수정해보도록 하겠습니다. 

```python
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
        # 들어오는 vocab_size 와 d_model 만큼 Embedding 을 시켜줍니다.
        # padding_idx 로 pad 토큰의 임베딩은 학습 중에도 0 으로 유지.
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # 포지셔널 인코딩
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)
        # 드롭아웃 (PE 합산 후 한 번)
        self.dropout = nn.Dropout(dropout)
        # 인코더를 num_layers 개 쌓기
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, dff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, tokens: Tensor, src_mask: Tensor | None = None) -> Tensor:
        # tokens: (B, T_src) 토큰 시퀀스
        # src_mask: (B, 1, 1, T_src) bool — 인코더는 패딩 마스크만 사용

        # 임베딩 후 sqrt(d_model) 로 스케일 (논문 §3.4)
        x = self.embedding(tokens) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, src_mask)

        return x  # (B, T_src, d_model)
```

  

  

**(5) Decoder** 

Decoder에서는 딱 두가지만 보면 됩니다. 

look ahead mask와 Encoder의 값을 어떻게 가져와서 사용하는지가 중요한 포인트이고 나머지는 Encoder 부분과 대부분 유사합니다. 

  

**1) look ahead mask**

Decoder에서 가장 큰 이슈는 값이 순차적으로 들어오지 않는다는 점에 있습니다. 

연산 속도를 증가시키기 위해 입력데이터를 한번에 받기 때문에 모델이 예측해야하는 단어들도 보이게 됩니다. 

이를 모델이 보지 못하도록 가려주는 방법이 look ahead mask 방법입니다. 

  

![](https://blog.kakaocdn.net/dna/vM4Ws/btrgHEm8QBV/AAAAAAAAAAAAAAAAAAAAAFUR8vcaQy1jJhZtFxZGmNuf4W-QAzfJQwuVwYTRQu8Q/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=Y4Mu25WkSqZD59nb4Z6pkGsrd3Q%3D)

출처 : 유튜브(https://youtu.be/xhY7m8QVKjo)

  

빨간색 부분이 마스킹 된 부분입니다.

빨간색이 실제 어텐션 연산에서 가리는 역할을 합니다.

이 덕분에 현재 단어를 기준으로 이전 단어들하고만 유사도를 구할 수 있습니다.

행을 Query, 열을 Key로 표현된 행렬임을 감안하고 천천히 행렬을 살펴봅시다.

  

예를 들어, Query 단어가 '나는'이라면 그 행에는 < s >까지의 열만 보입니다.

그 뒤 열은 아예 빨간색으로 칠해져 있어서 유사도를 구할 수 없도록 해놓았습니다.

저 빨간색 부분을 마스킹 함수로 구현해보겠습니다.

# 디코더의 첫번째 서브층(sublayer)에서 미래 토큰을 Mask하는 함수
```python
def create_look_ahead_mask(size: int, device=None) -> Tensor:
    # 하삼각이 True (대각선 포함) — 시점 t 는 0..t 까지만 본다
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))[None, None]


def combine_decoder_masks(tgt_tokens: Tensor, pad_id: int = 0) -> Tensor:
    # 디코더 self-attention 용 결합 마스크: look-ahead AND padding (둘 다 만족해야 keep)
    T = tgt_tokens.size(1)
    look_ahead = create_look_ahead_mask(T, device=tgt_tokens.device)  # (1,1,T,T)
    padding = create_padding_mask(tgt_tokens, pad_id=pad_id)          # (B,1,1,T)
    return look_ahead & padding                                        # (B,1,T,T)


# 예시
print(combine_decoder_masks(torch.tensor([[1, 2, 0, 4, 5]]), pad_id=0)[0, 0].int())

# 결과 (True=볼 수 있음=1, False=가림=0.
#       TF 코드와 0/1 의미가 정반대인 점에 주의 — PyTorch 재현은 bool 마스크 컨벤션 사용)
# tensor([[1, 0, 0, 0, 0],
#         [1, 1, 0, 0, 0],
#         [1, 1, 0, 0, 0],
#         [1, 1, 0, 1, 0],
#         [1, 1, 0, 1, 1]], dtype=torch.int32)
```

  

  

**2) Encoder-Decoder Attention** 

디코더의 두번째 서브층은 MultiheadAttention을 수행한다는 점에서는 이전의 어텐션들(인코더와 디코더의 첫번째 서브층)과 같지만, 셀프 어텐션은 아닙니다.

셀프 어텐션은 Query, Key, Value가 같은 경우를 말하는데, 인코더-디코더 어텐션은 Query가 디코더인 행렬인 반면, Key와 Value는 인코더 행렬이기 때문입니다. 다시 한 번 각 서브층에서의 Q, K, V의 관계를 정리해봅시다.

  * 인코더의 첫번째 서브층 : Query = Key = Value

  * 디코더의 첫번째 서브층 : Query = Key = Value

  * 디코더의 두번째 서브층 : Query : 디코더 행렬 / Key = Value : 인코더 행렬

디코더의 두번째 서브층을 확대해보면, 다음과 같이 인코더로부터 두 개의 화살표가 그려져 있습니다.

값만 Encoder에서 가져오고 나머지 연산은 모두 Encoder 내부에서 이루어진 연산과 동일합니다. 

![](https://blog.kakaocdn.net/dna/cfsFes/btrgDebAPpt/AAAAAAAAAAAAAAAAAAAAABykGSxpefMgVVCfHPpNFFQuYTJH2SckBX79Let48pRy/img.png?credential=yqXZFxpELC7KVnFOS48ylbz2pIh7yKj8&expires=1764514799&allow_ip=&allow_referer=&signature=fRg7Zw2uOYqf69cF6MXAqygo%2Fo4%3D)

출처 : tensorflow tutorial

  

이를 코드로 한번 구현해보겠습니다. 

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, dropout: float) -> None:
        super().__init__()
        # 3개의 서브층: ① masked self-attn  ② enc-dec cross-attn  ③ FFN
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
        # x: (B, T_tgt, d_model), enc_out: (B, T_src, d_model)

        # ① 마스크드 셀프 어텐션 (Q=K=V=x, look-ahead+padding 결합 마스크)
        x = self.sublayer1(x, lambda z: self.self_attn(z, z, z, look_ahead_mask)[0])
        # ② 디코더-인코더 cross-attention (Q=디코더, K=V=인코더 출력, src 패딩 마스크)
        x = self.sublayer2(x, lambda z: self.cross_attn(z, enc_out, enc_out, src_mask)[0])
        # ③ position-wise FFN
        x = self.sublayer3(x, self.ffn)
        return x  # (B, T_tgt, d_model)
```

  

이렇게 만들어진 Decoder를 여러 개로 연결해보겠습니다. 

```python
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
        # 디코더를 num_layers 개 쌓기
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, dff, dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        tokens: Tensor,
        enc_out: Tensor,
        look_ahead_mask: Tensor | None = None,
        src_mask: Tensor | None = None,
    ) -> Tensor:
        # tokens: (B, T_tgt) 토큰, enc_out: (B, T_src, d_model)
        # 디코더는 룩어헤드 마스크(첫번째 서브층)와 패딩 마스크(두번째 서브층) 둘 다 사용.
        x = self.embedding(tokens) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, enc_out, look_ahead_mask, src_mask)

        return x  # (B, T_tgt, d_model)
```

  

이 모든 것을 다 혼합하여 Transformer를 정의해보겠습니다. 

# config 는 §5-(1) 하이퍼파라미터에서 본 TransformerConfig dataclass
# (src/transformer/config.py / Notebook 01 과 동일).
```python
class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(
            vocab_size=config.vocab_size_src, num_layers=config.num_layers,
            d_model=config.d_model, num_heads=config.num_heads, dff=config.dff,
            max_len=config.max_len, dropout=config.dropout, pad_id=config.pad_id,
        )
        self.decoder = Decoder(
            vocab_size=config.vocab_size_tgt, num_layers=config.num_layers,
            d_model=config.d_model, num_heads=config.num_heads, dff=config.dff,
            max_len=config.max_len, dropout=config.dropout, pad_id=config.pad_id,
        )
        # 다음 단어 예측을 위한 출력층
        self.output_proj = nn.Linear(config.d_model, config.vocab_size_tgt)

    def _make_masks(self, src: Tensor, tgt: Tensor) -> tuple[Tensor, Tensor]:
        src_mask = create_padding_mask(src, pad_id=self.config.pad_id)
        tgt_mask = combine_decoder_masks(tgt, pad_id=self.config.pad_id)
        return src_mask, tgt_mask

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        # src: (B, T_src), tgt: (B, T_tgt) -> logits: (B, T_tgt, vocab_size_tgt)
        src_mask, tgt_mask = self._make_masks(src, tgt)
        enc_out = self.encoder(src, src_mask)
        dec_out = self.decoder(tgt, enc_out, tgt_mask, src_mask)
        return self.output_proj(dec_out)

    @torch.no_grad()
    def greedy_decode(self, src: Tensor, max_len: int,
                      start_id: int, end_id: int) -> Tensor:
        # start_id 로 시작해 한 토큰씩 argmax 로 생성. enc_out 은 1회만 계산해 재사용.
        self.train(False)
        B = src.size(0)
        src_mask = create_padding_mask(src, pad_id=self.config.pad_id)
        enc_out = self.encoder(src, src_mask)
        tgt = torch.full((B, 1), start_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len - 1):
            tgt_mask = combine_decoder_masks(tgt, pad_id=self.config.pad_id)
            dec_out = self.decoder(tgt, enc_out, tgt_mask, src_mask)
            logits = self.output_proj(dec_out)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            next_token = torch.where(
                finished.unsqueeze(1), torch.full_like(next_token, end_id), next_token
            )
            tgt = torch.cat([tgt, next_token], dim=1)
            finished = finished | (next_token.squeeze(1) == end_id)
            if finished.all():
                break
        return tgt  # (B, T_out)
```

  

이렇게 인코더–디코더–출력층까지 묶으면 완전한 Transformer 가 됩니다. 여기까지가 본 포스팅의 범위이며, 학습/추론 루프와 toy 데이터 수렴 데모는 노트북 `notebooks/11_toy_training_demo.ipynb` 에서 직접 실행하며 확인할 수 있습니다. (이 모델을 챗봇에 적용한 사례는 분량 관계상 별도 포스팅으로 분리합니다.)

  

  

6. 연구동향 

 -. Transformer 이 후 크게 세가지 관점에서 Transformer 모델을 변형한 모델이 활발히 연구되고 있습니다. 

  (1) 모델의 효율성 측면(Model Efficiency)

    * 한계점 : self-Attention 모듈로 긴 입력 시퀀스를 처리할 때, 연산과 메모리의 비효율성이 존재합니다. 

    * 대안방안 : LightWeight Attention, Divide and conquer methods 방법이 연구중에 있습니다. 

  (2) Model Generalization

    * 한계점 : Transformer는 기본적으로 유연한 구조의 성격을 지니며, 입력데이터의 구조적 bias에 대해서 최소한의 가정만을 하고 있어 적은 데이터셋으로 robust한 모델 학습에 어려움이 있습니다. 

    * 대안방안 : Structural bias나 regularization의 도입, Large-scale unlabeled data에 대한 사전학습이 연구되고 있습니다.

  (3) Model Adapation 

    * 이미지, 음성 등의 다양한 downstream task에 적용하기 위한 변형 연구가 이루어지고 있습니다. 

  

글이 너무 길어서 챗봇은 별도의 포스팅을 통해서 인사드리겠습니다. 

  

긴 글 읽어주셔서 너무 감사합니다.
