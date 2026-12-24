# RA-TCHIN v2.1 — 개발 및 실험 명세

**Residual Axial Temporal CHIN (Teacher-Free)**  
2026년 12월 24일 | 연구 설계안 | T-CHIN v2 후속 후보

> 목표: 단순 과거평균을 안정적으로 상회하는 금융 시계열 조건부 평균 예측기를 개발한다. 성능을 최우선으로 하고 해석력과 비용은 성능이 검증된 후보 사이에서 최적화한다. 지식 증류, LightGBM 교사, 교사의 예측값·중간표현·잔차를 학습 목표로 사용하는 절차는 전부 제외한다. 신규 실험 결과는 아직 없다.

## 1. 기존 결과와 설계 변경의 근거

기존 T-CHIN 예측 성능 원인 분석 보고서 기준: 33개 변수 그룹, 실제 62개 피처 + 161개 mask/age 파생 피처(총 223개), 기본 120 거래일 이력, 17개 250일 OOS window(2007-10-05~2024-12-18). 2024-12-19 이후는 잠금 테스트로 유지한다.

| 시계(거래일) | 1 | 5 | 20 | 60 | 120 |
|---|---:|---:|---:|---:|---:|
| P3 OOS R² vs historical mean | -0.017 | -0.013 | -0.094 | -0.105 | -0.086 |
| Hybrid OOS R² vs historical mean | -0.018 | -0.020 | -0.048 | -0.126 | -0.140 |
| P3 NLL - GARCH NLL | 0.038 | 0.058 | 0.156 | 0.442 | 0.316 |
| Hybrid NLL - GARCH NLL | 0.009 | 0.014 | 0.024 | 0.033 | 0.034 |

- GARCH 기반 분산 결합은 NLL 격차를 낮췄으나 조건부 평균의 성능을 복구하지 못했다. 평균과 분산 실패를 분리해야 한다.
- 5일 예측 상관 약 0.055 및 과대한 예측 진폭(약 3배)이 보고되었다. 1일 상관 약 0.006. Shrinkage는 진폭을 낮추지만 상관 자체를 창조하지 않는다.
- P3는 튜닝에서 64/85회 우세했으나 12/64회만 OOS에서 우위를 유지했다. P1 68/17, P2 71/12, Hybrid 73/28(우세/유지). 선택 과적합을 의심할 근거이며, 85개 비교는 중첩 의존성을 갖는다.
- 기존 P3 약 17만, P1 약 8만 파라미터(단일 시계). 기존 fold 학습 표본 1,659~5,659(최신 최종 fold 5,909). 120일 horizon의 비중첩 블록은 단순 계산상 약 13~47개이며 엄밀한 유효표본수는 아니다.
- 합성검증 1/3/10% 신호에서 P3 회수율 -23/-3/2%, P1 all -18/0/19%, small P1 5/24/38%, oracle 94/98/99%. 2개 window, 4개 seed의 1일 실험으로, 표적 종목 중심의 최근 5일 신호에 한정된다.
- 120일 ARIMAX 9.8%, P2 8.2%는 탐색적 관찰. 2008~2009 제외 후 P3 20/60/120일 R² -0.021/-0.015/0.002이나 위기 삭제를 정식 평가로 취급하지 않는다.

| 원인 가설 | 분리 검증 | 대응 |
|---|---|---|
| 조건부 평균 진폭 과대 | OOF correlation·slope·MSE | baseline + 축소 잔차 |
| 복잡도 대비 유효 표본 부족 | null, 1/3/10% planted signal | 저차·저랭크부터 |
| lag basis의 표현 부족 | exact 5d projection | 원형 통계 shortcut |
| 평균·분산 목적 충돌 | MSE vs fixed scale NLL vs joint NLL | 평균 학습 독립 |
| 시간·변수 동적 관계 부족 | Time-only/Variable-only/Axial | 축분리 attention |
| tuning 과적합 | nested walk-forward | 탐색 축소, locked test |

## 2. 제안 범위

RA-TCHIN은 기존 CHIN의 명시적 signed interaction에 예측 수준 residual shrinkage, 내부 Pre-LN residual, 시간/변수 attention, 선택적 가중치 공유 반복 블록을 결합한다. 모든 학습은 관측된 실제 실현 수익률을 기준으로 한다.

| 구성 | 기본 정책 |
|---|---|
| Historical mean residual | 사용; zero correction 허용 |
| Linear skip + CHIN | 사용; 각각의 기여 검증 |
| Pre-LN residual | 사용 |
| Time/Variable axial attention | 실험 후 선택 |
| Loop (shared block) | K=1 기본, K=2/3 후보 |
| Signed pair | 보존, 저랭크·희소 |
| 3차 이상 | 초기 제외, pair 성능 확보 이후만 |
| Teacher, KD, LGBM loss | 완전 제외 |
| GARCH | 독립 benchmark 및 선택적 scale, 교사 아님 |

Residual 연결은 학습 최적화 수단, residual shrinkage는 통계적 위험 제어 수단이다. Loop parameter sharing은 파라미터 감소 수단이나 연산량 및 활성 메모리를 자동으로 감소시키지 않는다.

## 3. 문제 정의 및 point-in-time 데이터

거래일 t의 실제 예측 cutoff(예: 한국장 종가 직후)를 고정한다. 미국 해당 날짜 종가가 아직 확정되지 않았다면 이전 미국 거래일 확정값만 사용한다. 공표 timestamp 및 vintage를 경제지표에 적용하고 기업행사는 당시 알려진 정보만 사용한다.

$$
X_t\in\mathbb R^{L\times F},\quad M_t\in\{0,1\}^{L\times F},\quad A_t\in\mathbb R_+^{L\times F},
\quad y_{t,h}=\log(P_{t+h}/P_t),\quad h\in\{1,5,20,60,120\}.
$$

P는 사전 정의한 기업행사 정합 가격. 수정주가 총수익률과 실제 종가 예측을 혼합하지 않는다. 추세는 60/120 거래일 누적 로그수익률 또는 사전 정의한 threshold 기반 상승/중립/하락. 로그수익률 중앙값을 추정할 때 가격 중앙값은 $P_t\exp(\hat y)$; 로그수익률 평균의 exp 변환이 기대 가격이라는 보장은 없다.

- target 가격/거래량/변동성, SK하이닉스·NVDA 등 관련 주가, SOXX/SOXL 등 ETF, 환율·금리·VIX·공포탐욕, 유가·금, 시장 지수 등. SOXL의 일일 레버리지 리밸런싱을 유의한다.
- 원시 레벨보다 log-return, volatility, spread, volume z-score 중심. 음수 가격 가능 원자재는 정의 가능한 변화량 사용. 최근 1/5/20일 수익률, 5/20일 volatility, 업종/시장 수익률을 exact shortcut으로 보존.
- 휴장·미공표를 zero return으로 처리하지 않는다. forward-fill age와 mask 기록. scaling, winsorization, basis fit, imputation은 fold의 훈련 정보에만 fit.
- horizon별 label_end=t+h. 과거 origin이라도 label maturity 이전이면 train/tune/calibration에 사용 금지.

## 4. Historical-mean residual forecast

$$
m_{t,h}=\frac{1}{|\mathcal I_{t,h}|}\sum_{s\in\mathcal I_{t,h}}y_{s,h},
\qquad \mathcal I_{t,h}=\{s:s+h\le t,\ s\in\text{allowed history}\}.
$$

기존 historical mean 정의를 재현하고 expanding/rolling variant는 별도 비교한다. 학습 target의 baseline도 당시 관측 가능 정보만 이용한다.

$$
\hat\mu_{t,h}=m_{t,h}+\lambda_{L,h}\ell_{t,h}+\lambda_{C,h}f_{\theta,h}(X_t,M_t,A_t),
\quad \ell_{t,h}=\beta_h^\top z_t.
$$

z는 fold 내부 표준화한 exact lag 및 통계 피처. Ridge/Elastic Net을 통해 linear skip의 자유도를 통제한다. CHIN은 비선형 효과를 후보로 학습한다. joint training에서는 두 경로의 중복과 기여도 비식별성이 있을 수 있다. 보조 실험에서 linear fit 고정 후 actual residual을 학습하되 expanding cross-fit residual을 활용한다. 자체 모델의 실제 예측오차 보정이지 교사 예측 모사가 아니다.

### 4.1 검증 기반 shrinkage

단일 correction d, baseline 오차 e=y-m에 대해 과거 OOF calibration 표본에서:

$$
\lambda_h^\star=\arg\min_{0\le\lambda\le1}\sum_i(e_{i,h}-\lambda d_{i,h})^2+\eta_h\lambda^2
=\operatorname{clip}_{[0,1]}\frac{\sum_i e_{i,h}d_{i,h}}{\sum_i d_{i,h}^2+\eta_h}.
$$

두 branch는 joint constrained ridge 또는 사전 명시한 staged residual로 보정한다. 같은 e에 각각 fit 후 합산하면 중복 신호 과대평가 위험이 있다.

$$
R(\lambda)-R(0)=\lambda^2\mathbb E[d^2]-2\lambda\mathbb E[ed].
$$

lambda=0은 기준선 복귀. 양의 correlation과 과도한 amplitude가 공존할 수 있다. population risk 개선 가능성이 유한 검증 표본에서 미래 성능을 보장하지 않는다. horizon별 보정부터 시작하며 regime별 계수는 충분한 표본에서 partial pooling으로 검토. raw/corrected R², gate 및 shrink factor 모두 기록. 미래 test 값을 사용한 재보정 금지.

## 5. 축분리 시계열 인코더

### 5.1 Group token 및 patch

$X\in\mathbb R^{B\times L\times F}$에서 변수별 그룹 j=1…p(p=33), 시간 patch q=1…T를 구성한다. L=120, daily T=120 및 5일 non-overlap T=24 비교. 최근 5일 exact shortcut 보존; 추가 후보는 recent-daily + older patch. patch 안의 순서·relative age를 보존한다.

$$
H^0_{b,q,j}=\phi_j(X_{b,\mathcal P_q,j},M_{b,\mathcal P_q,j},A_{b,\mathcal P_q,j})+e_j+e_q,\quad H^0\in\mathbb R^{B\times T\times p\times d}.
$$

공유 projection + group embedding 기본, 그룹별 피처 차원은 padding/mask. patch가 전부 unavailable이면 invalid query/key 처리. all-invalid sequence는 안전한 dummy key를 열고 결과 0. forward-filled 정보는 age 반영. B축은 절대 섞지 않는다.

### 5.2 Temporal → Variable attention (Pre-LN residual)

$$
U=H+\alpha_T\operatorname{MHA}_T(\operatorname{LN}(H);M),\quad
V=U+\alpha_V\operatorname{MHA}_V(\operatorname{LN}(U);M),
$$
$$
F_\theta(H)=V+\alpha_F\operatorname{FFN}(\operatorname{LN}(V)).
$$

Time: [B*p,T,d], mask [B*p,T]. Variable: [B*T,p,d], mask [B*T,p]. 각 residual 후 invalid token zero. alpha 초기 0.1~0.5 또는 1 대조군; 0이면 초기 branch gradient가 차단될 수 있다. 최종 origin forecast만 하면 관측 window 내부 bidirectional attention 허용. timestep별 auxiliary label/prefix output은 causal mask 별도.

시간축에서 NVDA 과거 흐름을 요약한 후 변수축에서 하이닉스·환율·SOXL 등의 시변 관계를 학습하며 후속 블록을 통해 재정제한다. 인과관계 증명은 아니다. EXAONE Tabular CAST의 sample/feature 축 교대 개념을 참고하되 sample 간 ICL, pretrained model은 가져오지 않는다. 여기서는 동일 origin의 시간 patch가 행이다. Crossformer의 cross-time/cross-dimension 구조와 직접 관련되며 단순 결합만으로 신규성을 주장하지 않는다.

### 5.3 계산비용

Dense joint score $O(T^2p^2d)$, axial score $O((pT^2+Tp^2)d)$; projection/FFN 별도 $O(Tpd^2)$.

| p | T | joint score/head | axial | 이론비 |
|---:|---:|---:|---:|---:|
| 33 | 120 | 15,681,600 | 605,880 | 25.88x |
| 33 | 24 | 627,264 | 45,144 | 13.89x |

이는 score element 수 비이며 실제 GPU 속도비가 아니다. SDPA kernel, mask, projection, CHIN 비용을 실측한다.

## 6. 선택적 Loop Transformer

$$
H^{k+1}=(1-\gamma)F_\theta(H^k)+\gamma H^0,\quad k=0,\ldots,K-1.
$$

K=1 기본, K=2/3 비교. gamma=0 기본, 0.1/0.2 anchor는 선택적 heuristic. 같은 블록 공유로 반복 정제 효과를 검증한다. 동일 depth의 untied block 대조로 capacity와 sharing 효과 분리. 파라미터는 공유되나 forward 연산 및 activation 저장량은 대체로 K에 비례하며 checkpointing은 연산 추가. 추론 K를 임의 변경하거나 adaptive halting은 제외. Looped Transformer의 ICL 이론은 금융 예측 증거가 아니다.

## 7. CHIN core — 명시적 signed 상호작용

고정 lag basis $B\in\mathbb R^{L\times R}$와 관측 mask로 각 그룹 j의 scalar return channel을 압축한다. 다채널 확장은 group/channel basis로 정의하되 최초에는 대표 return과 원형 통계를 사용한다.

$$
u_{t,j,r}=\frac{\sum_{\ell=0}^{L-1}B_{\ell r}m_{t-\ell,j}x_{t-\ell,j}}{\epsilon+\sum_{\ell=0}^{L-1}|B_{\ell r}|m_{t-\ell,j}}.
$$

최근 1/5/20일 basis 및 exact shortcut 포함. normalization에 따른 sum/mean scale 차이를 보정. basis에서 recent 5d return projection 오차를 train 및 holdout으로 검증.

$$
f_{\theta,h}=b_h+\sum_j a_{j,h}(u_j)+\sum_{(j,k)\in\mathcal E}
g_{jk,h}(c_t)\sum_{r=1}^{R_q}w_{jk,h,r}(v_{j,r}^\top u_j)(v_{k,r}^\top u_k).
$$

- R=4/8, pair rank R_q=2/4 초기. p=33의 528개 pair 중 10~30개 후보. 도메인 기반 고정 후보 및 train OOF residual 기반 screening. screening 없는 대조군도 비교.
- $g_{jk,h}(c)=\tanh(\omega^\top_{jk,h}c+b_{jk,h})$는 signed contextual gate. c는 axial masked pooled representation 및 시장 국면 요약. pair sign은 gate 단독이 아니라 전체 $I_{jk}$에서 판단. gate와 w product의 scale/sign 비식별성 존재.
- 3차 이상 초기 배제. pair 개선 및 synthetic 고차 회수 이후에만 추가.

### 7.1 XAI

$$
\hat\mu=m+\lambda_L\ell+\lambda_C b+\lambda_C\sum_j a_j+\lambda_C\sum_{j,k}I_{jk}.
$$

각 예측별 main/pair/horizon/lag ledger를 기록하고 합산 검증한다. context c가 전 변수에 의존하면 implicit 고차 항이 존재하므로 **contextual additive ledger**이지 순수 functional ANOVA나 인과 기여가 아니다. static gate/시장 context 제한/contextual gate 비교. 필요하면 train reference distribution에서 lower-order projection 제거를 검토하나 상관된 변수에서는 분해 정의에 의존한다. masking/perturbation 후 전체 forward sensitivity 측정. attention map은 진단용이지 SHAP 대체를 보장하지 않는다.

## 8. 학습 목적 함수

### 8.1 평균 중심

시계별 train robust scale $s_h$, 사전 고정 weight $w_h$, matured-label mask $m^y$.

$$
\min_{\beta,\theta}\frac{\sum_{i,h}w_h m^y_{i,h}[(y_{i,h}-m_{i,h}-\ell_{i,h}-f_{\theta,h})/s_h]^2}{\sum_{i,h}w_h m^y_{i,h}}
+\rho_2\|\theta\|_2^2+\rho_L\|\beta\|_2^2+\rho_E\sum_{(j,k)}\|w_{jk}\|_2.
$$

MSE를 primary로 하고 Huber는 robust 대조군(조건부 평균과 반드시 일치하지 않음). calibration lambda는 past OOF에서 별도 추정. joint vs staged linear+actual residual 실험 구분. 정규화는 ridge prior 및 group sparsity 해석과 연결되지만 causal 보장은 없다.

### 8.2 선택적 확률 예측

$$
y_{t,h}\mid X_t\sim t_{\nu_h}(\hat\mu_{t,h},\sigma_{t,h}),\quad \nu_h>2,\quad\sigma_{t,h}>0.
$$

t-scale sigma와 표준편차 $\sigma\sqrt{\nu/(\nu-2)}$ 구분. GARCH 표준편차는 t-scale로 변환, horizon aggregation은 conditional covariance 가정에 맞추거나 horizon별 별도 적합. sqrt(h)는 일반 법칙 아님.

- Pure: mean head freeze 후 scale head(softplus+floor) 실현 수익률로 학습. GARCH 없음.
- Optional GARCH-scale: 실제 return으로 독립 적합한 scale을 결합; 교사 loss·pseudo-label·증류 없음.
- Joint Student-t NLL은 scale weighting이 mean을 왜곡할 수 있어 독립 평균 MSE 대비 검증. Mean 악화 시 reject.
- NLL/CRPS/coverage/PIT/VaR breach는 확률 검증이며 R² 대체가 아님.

## 9. 구현 스켈레톤

PyTorch 핵심 axial block 예시(문서 제작 환경에서는 PyTorch 실행 검증하지 않음). Data ingestion, group tokenizer, CHIN head, split pipeline는 별도 구현한다.

~~~python
from __future__ import annotations
import torch
from torch import Tensor, nn

class AxialBlock(nn.Module):
    """Pre-LN temporal/variable attention within one origin window."""
    def __init__(self, d: int = 32, heads: int = 2,
                 dropout: float = 0.1, expansion: int = 2) -> None:
        super().__init__()
        self.nt, self.nv, self.nf = (nn.LayerNorm(d) for _ in range(3))
        self.at = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.av = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * expansion), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d * expansion, d))
        self.scale = nn.Parameter(torch.full((3,), 0.2))

    @staticmethod
    def _attn(layer: nn.MultiheadAttention, x: Tensor, valid: Tensor) -> Tensor:
        """All-invalid rows: open a dummy key, then zero invalid query outputs."""
        padding = (~valid).clone()
        padding[:, 0] = padding[:, 0] & valid.any(dim=1)
        x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        out, _ = layer(x, x, x, key_padding_mask=padding, need_weights=False)
        return out.masked_fill(~valid.unsqueeze(-1), 0.0)

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        """x: [B,T,P,D]; valid: [B,T,P] boolean."""
        b, t, p, d = x.shape
        mask = valid.unsqueeze(-1)
        x = x.masked_fill(~mask, 0.0)
        z = self.nt(x).transpose(1, 2).reshape(b * p, t, d)
        m = valid.transpose(1, 2).reshape(b * p, t)
        z = self._attn(self.at, z, m).reshape(b, p, t, d).transpose(1, 2)
        x = (x + self.scale[0] * z).masked_fill(~mask, 0.0)
        z = self.nv(x).reshape(b * t, p, d)
        z = self._attn(self.av, z, valid.reshape(b * t, p)).reshape(b, t, p, d)
        x = (x + self.scale[1] * z).masked_fill(~mask, 0.0)
        return (x + self.scale[2] * self.ff(self.nf(x))).masked_fill(~mask, 0.0)

class SharedAxialEncoder(nn.Module):
    """Weight-tied iterations; no cross-batch attention."""
    def __init__(self, block: AxialBlock, steps: int = 1, anchor: float = 0.0) -> None:
        super().__init__()
        if steps < 1 or not 0.0 <= anchor < 1.0:
            raise ValueError("Invalid steps/anchor")
        self.block, self.steps, self.anchor = block, steps, anchor

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        h0 = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        h = h0
        for _ in range(self.steps):  # sequential dependence: O(K)
            h = (1 - self.anchor) * self.block(h, valid) + self.anchor * h0
        return h
~~~

Unit tests: shape, dtype, B permutation equivariance, invalid token perturbation invariance, all-missing finite forward/backward, K=1 동일성, weight sharing parameter ID, cutoff 이후 정보 변조 불변성, mask semantics. SDPA kernel profile.

~~~python
import numpy as np
from numpy.typing import NDArray

def fit_shrinkage(error: NDArray[np.float64], correction: NDArray[np.float64],
                  eta: float = 0.0) -> float:
    """Scalar calibration on point-in-time OOF predictions only."""
    if error.shape != correction.shape or eta < 0:
        raise ValueError("shape mismatch or negative eta")
    finite = np.isfinite(error) & np.isfinite(correction)
    e, d = error[finite], correction[finite]
    denominator = float(d @ d) + eta
    return float(np.clip((e @ d) / denominator, 0.0, 1.0)) if denominator > 0 else 0.0
~~~

## 10. 단계적 실험 (성능 우선)

| ID | 모형 / 실험 | 비교 목적 |
|---|---|---|
| B0 | Historical mean, zero return | 필수 기준선 |
| B1 | Ridge/Elastic Net exact lag, ARIMAX | 선형·시차 신호 |
| B2 | GARCH distribution / MLP / DLinear | 비교, LGBM 독립 선택 |
| D0 | 기존 T-CHIN OOF correction + shrink | 재학습 없는 진폭 진단 |
| R0 | baseline + linear skip, shrink | 약신호 최소 구조 |
| R1 | R0 + small CHIN main/pair, no attention | 비선형 가치 |
| R2-T | R1 + Time-only | temporal 표현 |
| R2-V | R1 + Variable-only | 변수 관계 |
| R2-A | R1 + Axial K=1 | 양축 추가 가치 |
| R3-Tied | R2-A K=2/3 shared | 반복 정제 |
| R3-Untied | R2-A depth=2/3 untied | 동일 depth 비교 |
| R4 | optional triple / probabilistic head | 선행 통과 이후만 |

경량 PatchTST, iTransformer, Crossformer 중 동일 자원에서 가능한 benchmark 선별. 모든 모델 동일 cutoff/horizon/target/scoring과 tuning budget. Single-horizon 먼저, multi-horizon 공유는 별도 실험 (negative transfer 체크).

### 10.1 Stage 0: 재현 및 baseline 진단

기존 17 dev fold, history mean 정의/score alignment/market timestamp/scaler train range/label maturity 재현. D0 OOF residual, calibration slope, correlation, amplitude 확인. 각 origin의 train/tune/calibration 모두 past-only여야 함. Exact recent 5d basis의 train projection 및 holdout projection R²/amplitude를 검증하여 표현력 실패와 최적화 실패를 분리.

### 10.2 Stage 1: synthetic positive 및 negative control

실제 X의 correlation/missingness 유지, 독립 noise로 nominal SNR 설정:

$$
Y^{syn}=\sqrt{\rho}S(X)+\sqrt{1-\rho}\epsilon,\quad
\mathbb E[S]=0,\ \operatorname{Var}(S)=1,\ \epsilon\sim N(0,1).
$$

rho=0/0.01/0.03/0.10. ① null ② recent 5d target linear ③ NVDA lag × FX cross-variable ④ regime-dependent sign reversal ⑤ nonlinear lag 조합 ⑥ optional triple/XOR. 모든 효과는 causal availability에 맞춰 생성. Oracle은 알려진 합성 S로 평가하는 비교 기준일 뿐 교사 아님. Seed 최소 8개 권장, 복수 fold/regime의 median 및 변동성. 실제 성과와 합성 성과 구분.

초기 heuristic: 3% 신호 회수율 50% 이상(회수율 분모 oracle 또는 이론 R² 정의를 고정), null에서 raw correction 음의 R² 여부와 calibrated baseline 복귀를 검토. 통계적 보증이 아니다. 실패 시 basis·loss·regularization 확인, 구조 확대 보류.

### 10.3 Stage 2: 실제 OOS

Nested chronological walk-forward. Outer origin t에서 training label_end≤cutoff. inner train/validation/calibration boundary마다 미성숙 label purge. Lookback의 과거 겹침 자체와 label overlap을 구분, strict nonoverlap sensitivity. 각 outer test 이전 hyperparameter/feature/threshold/calibration 고정. daily vs periodic refresh 사전 정의.

Train → inner validation (selection/early stopping) → 별도 past OOF calibration → next-fold prediction. 필요시 inner rolling crossfit으로 selection/calibration 분리. 기존 17-window dev는 모델 설계에 사용됐으므로 완전 미관측 아님.

$$
R^2_{\mathrm{OOS},h}=1-\frac{\sum_t(y_{t,h}-\hat\mu_{t,h})^2}{\sum_t(y_{t,h}-m_{t,h})^2}.
$$

- Primary: horizon별 pooled OOS R², MSE ratio; 사전 aggregate 필요시 horizon별 MSE ratio 동일 가중. Historical mean/R0 대비 추가 개선.
- Diagnostic: raw/calibrated correlation, bias, slope/intercept(평가용), std ratio, sign accuracy 및 baseline, fold별 tail/worst crisis loss.
- Inference: 타깃 overlap 반영한 HAC/DM 또는 paired moving-block bootstrap loss differential, block length h 이상 출발점 및 sensitivity. long horizon uncertainty 명시. Nested forecast DM 한계, Clark-West 보조(해당 가정에서). 복수 모델/시계 비교는 사전 primary와 Holm 보정 또는 exploratory 표기.
- 위기 포함 전체 primary; 위기 제외는 robustness. 기존 17 fold를 독립 표본처럼 다루지 않는다.

채택: raw와 calibrated 모두 확인, baseline 대비 positive OOS R² 및 이전 단계 대비 loss 감소·window 개선 방향·비용을 검증. 수치 threshold는 dev 전 사전 지정. 유의성 부족이면 확정 개선 주장 금지. 개선 후보가 없으면 historical mean/R0 유지. Locked test(2024-12-19 이후)는 frozen model evaluation으로 한 번만 수행; 확보 데이터와 horizon maturity 확인.

## 11. 운영 및 비용

| 항목 | 초기 탐색값 |
|---|---|
| L, T | 120, 24/120 |
| d/head | 16/32, 1/2 |
| K | 1, 이후 2/3 |
| FFN expansion | 1/2 |
| lag basis/pair rank | 4/8, 2/4 |
| pair budget | 10/20/30 |
| dropout | 0.05~0.15 |
| AdamW lr | 3e-4~1e-3, grad clip |
| batch | 16/32/64 |
| tuning | 후보별 10~20 trial 이하 시작 |

RTX 4070 Ti 12GB 목표. 값은 탐색 출발점이지 실측 아님. max memory, parameter count, training wall-clock, inference p50/p95/p99(batch1 및 batch>1, GPU warm-up/sync), CPU preprocessing, daily refresh 부하, 실패율 측정. torch.compile/SDPA, bf16/fp16은 안정성 확인 후 사용. loop 연산 증가 대비 이득이 없으면 제외.

모듈: data(point-in-time parquet, 거래 calendar, immutable snapshot), features(train scaler/basis/group/shortcut), models(baseline/linear/CHIN/axial/tied/scale), training(purged split/tuning/crossfit/shrink, teacher 삭제), evaluation(synthetic oracle/OOS/XAI/cost/locked guard), serving(as-of ingestion/fallback/artifact registry/drift). Python 3.11, PyTorch CUDA(실제 driver 확인), numpy/pandas/pyarrow, sklearn/scipy, statsmodels/arch, optuna 선택, lockfile.

## 12. Acceptance checklist

- [ ] 기존 baseline 및 날짜/label maturity 누수 테스트
- [ ] teacher/pseudo-label/KD loss 없음
- [ ] actual target objective 및 past-only OOF calibration
- [ ] null/linear/cross-lag/regime synthetic, basis projection
- [ ] R0/R1/R2-T/V/A/K=1/2/3 tied/untied ablation (후속 조건부)
- [ ] raw/calibrated prediction, lambda/ledger 저장
- [ ] 시계별 pooled OOS R², uncertainty, crisis 포함, latency/peak memory
- [ ] dev vs locked test 분리, 선택 로그
- [ ] 개선 없음 → baseline 유지

예측 schema: origin, cutoff_ts, target_end, horizon, model_id, fold_id, seed, y_true, m_hist, pred_linear, pred_chin, shrink_linear, shrink_chin, mu_raw, mu_calibrated, scale, nu, valid_fraction, train_snapshot_hash, config_hash. 실제 미래 y_true는 null. 실현 후 scoring 및 audit.

## 13. 연구 포지셔닝 및 참고문헌

연구 질문: 약신호 금융 시계열에서 baseline-anchored residual 및 CHIN의 명시적 signed interaction에 시간·변수 attention과 공유 반복을 결합하면 OOS 정확도 및 실용적 해석력을 개선하는가? Axial/residual/loop 각각은 선행기술이다. 신규성은 금융 약신호 조건의 결합 설계·검증에서 평가하고 성능이 없으면 negative result를 보고한다.

1. 내부 자료: CHIN v2, CHIN v3.1-Lite, CHIN-XAI 연구 초안; T-CHIN v2 논문/개발 명세(2026-12-18); T-CHIN 예측 성능 원인 분석(2026-12-24).
2. He et al. (2016). Identity Mappings in Deep Residual Networks. ECCV. https://arxiv.org/abs/1603.05027
3. Zhang & Yan (2023). Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting. ICLR. https://github.com/Thinklab-SJTU/Crossformer
4. LG AI Research. EXAONE Tabular 1.0 및 CAST 개요. https://www.lgresearch.ai/blog/view?seq=696 ; https://arxiv.org/abs/2608.25774
5. Gatmiry et al. (2024). Can Looped Transformers Learn to Implement Multi-step Gradient Descent for In-context Learning? https://arxiv.org/abs/2410.08292
6. Campbell & Thompson (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? RFS. https://doi.org/10.1093/rfs/hhm055
7. Welch & Goyal (2008). A Comprehensive Look at the Empirical Performance of Equity Premium Prediction. RFS. https://www.nber.org/papers/w10483
8. Gu, Kelly & Xiu (2020). Empirical Asset Pricing via Machine Learning. RFS. https://doi.org/10.1093/rfs/hhaa009
9. Lengerich et al. (2020). Purifying Interaction Effects with the Functional ANOVA: An Efficient Algorithm for Recovering Identifiable Additive Models. AISTATS. https://proceedings.mlr.press/v108/lengerich20a.html

**권고:** 첫 실행 D0 → R0 → R1 → R2-A. R2가 개선하지 않으면 loop 확대 우선순위 없음. 결과가 뒷받침하는 최소 구조를 선택한다.
