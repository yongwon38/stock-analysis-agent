# T-CHIN v2 — 개발 및 실험 명세

**Temporal Contextual Higher-order Interaction Network**  
금융 다변량 시계열의 예측을 위한 시장 국면 의존적 시차·고차 상호작용 학습  
작성일: 2026-12-18 | 상태: 연구·개발 제안 (신규 실증 미수행)

## 0. 의사결정 요약

T-CHIN을 CHIN v2의 명시적 비선형 상호작용 학습에서 출발해 CHIN v3.1-Lite의 예산 인식형 구조 탐색, CHIN-XAI의 내재적 설명을 결합한 금융 다중 시계 모델로 확장한다. 최우선 기준은 **독립적인 미래 기간에서의 예측 성능**이다. 계산 효율과 설명력을 위해 성능을 희생하는 것을 기본 전제로 하지 않는다.

| 우선순위 | 원칙 |
|---|---|
| 1 | 수익률 점·분포 예측의 out-of-sample 성능 |
| 2 | 시장 국면 변화, 종목 간 일반화, 누수 방지 및 불확실성 검증 |
| 3 | 설명의 완전성뿐 아니라 상호작용 복원·안정성 |
| 4 | 훈련·탐색·재학습·추론·설명의 실제 비용 |

- **T-CHIN Full/Pure**: 명시적 시차·변수 상호작용 모델. 신규 구조의 독립적 성능 확인.
- **T-CHIN-Lite**: 고정 기저 캐싱·벡터화·다중 충실도 탐색 및 희소 후보. Full과 비열등성을 비교.
- **T-CHIN-XAI**: 선택적 설명 모듈. 예측모형의 변경 없이 항별 출력 및 민감도 제공.
- **T-CHIN-Distilled / Hybrid**: 독립 모델보다 성능이 좋을 경우 채택할 수 있는 별도 연구 경로. Teacher-free는 필수 제약이 아니다.

기존 CHIN-XAI 초안에 보고된 CHIN v2 E02 합성 결과는 강신호 R²=0.5에서 혼합차분 상관 0.81, 약신호 R²=0.03에서는 0.05였다. 강신호/약신호 기울기 부호 정확도는 0.96/0.84였다. 이는 기존 야구 실험 결과이며 T-CHIN 실측이 아니다. 예측 적합도와 설명 복원이 별개라는 점이 금융 약신호 연구의 출발점이다.

## 1. 문제 정의, 데이터 계약

예측 시점 τ는 예컨대 한국거래소 당일 장 마감 직후로 고정한다. 대상 자산 a(초기 삼성전자, 후속 다종목), 거래일 t, lookback L, 변수 그룹 수 p, forecast horizon h∈H={1,5,20,60,120}를 정의한다. 60·120거래일은 약 3·6개월의 근사다.

$$
\mathbf X_{a,t}=[x_{a,t-\ell,j}]_{\ell=0}^{L-1}{}_{j=1}^{p}\in\mathbb R^{L\times p},
\qquad y_{a,t,h}=\log (P_{a,t+h}/P_{a,t}).
$$

각 그룹에는 원시 지표, 파생변수·결측 마스크가 들어갈 수 있다. p는 설명상 그룹 수이며 구현의 실제 feature 수 d와 구분한다. 조정가격 기준 수익률과 실제 명목 종가는 기업행동(배당·분할 등)이 있을 때 다르므로 가격 정의를 문서화하고, 원화 명목 종가를 원하면 기업행동 및 당시 알려진 조정 정보를 명시적으로 처리한다. 로그수익률 예측의 가격 복원은 동일한 가격 정의에서만 유효하다.

### 1.1 입력 후보

| 그룹 | 입력 및 변환 | 주의 |
|---|---|---|
| 대상 종목 | 삼성전자 OHLCV, 일별 로그수익률, 거래량 변화, 실현변동성, 수급 | 장 마감 시 실제 이용 가능 여부 확인 |
| 동종 종목 | SK하이닉스, NVDA, TSMC, AMD, Micron, ASML 등 | 미국 전 거래 세션·휴일을 명시 |
| 산업 ETF | SOXX, SMH, SOXL | SOXL은 일일 레버리지 상품이므로 장기 가격 수준의 해석 제한 |
| 시장 | KOSPI, KOSDAQ, SPY, QQQ | 공통 요인과 시장 초과수익률 비교 |
| 거시 | USD/KRW, DXY, VIX, VKOSPI, Fear & Greed, 2·10년 금리 및 스프레드 | 시각/공표 지연·데이터 vintage |
| 원자재 | WTI, Brent, 금, 구리 | 선물 롤·거래 시각·음수 가격 사례 주의 |
| 펀더멘털/산업 | 실적, PER/PBR, EPS 전망, DRAM/NAND 가격, 수출 | 공시일·revision·데이터 라이선스 확인 |

변환은 원시 가격을 맹목적으로 모두 로그변환하지 않는다. 금리는 bp 변화, 위험지수는 수준 및 변화, 가격은 양수 조건에서 로그수익률, 펀더멘털은 당시 알려진 스냅샷을 사용한다. 원시 값, 파생변수, 계산 창, 시각, 출처, 결측 규칙을 feature manifest로 관리한다.

### 1.2 Point-in-time 데이터 파이프라인

- 각 관측치에 event_time, available_at, source_id, vintage, asset, value를 보관. 예측 cutoff τ 이하에서만 as-of join.
- 한국과 미국의 날짜를 그대로 조인하지 않는다. 동일 날짜 미국 장 마감 정보는 한국 장 마감 시점에 미래일 수 있다.
- 휴장/발표 간격은 최신 관측값과 age/mask를 사용하되, 반복된 값의 수익률을 실제 0수익률로 오인하지 않는다. 무제한 forward-fill 및 미래 방향 보간 금지.
- 학습 fold로만 스케일러·winsorization 기준·기저 중심화·시장 상태 인코더·참조분포를 적합. 테스트 수정 금지.
- 유니버스는 가능한 point-in-time 구성(상장폐지 포함), 종목 코드 변경·기업행동·생존자 편향 점검.
- 예측 대상과 관측 거래일을 명시해 horizon별 label_start/end 및 유효 마스크를 생성. 120일 미성숙 레이블은 미관측으로 처리.
- 실제 공개 데이터의 커버리지, 비용, 라이선스 및 장기 vintage 확보 가능성은 착수 시 검증. 모든 변수의 15년 데이터가 확보된다고 가정하지 않는다.

## 2. 아키텍처

```mermaid
flowchart TD
    A["X: B × L × d / mask · age"] --> B["고정 값 기저 캐시 + 변수별 다중 시차 기저/TCN"]
    B --> C["변수별 경로 중심화 / 저랭크 투영"]
    C --> D["주효과 + 2차 시차 상호작용 + 선택적 고차 atom"]
    A --> E["과거 기반 시장 국면 인코더 / 마스킹"]
    E --> F["Signed lag-mixture gate"]
    F --> D
    D --> G["공유 + horizon별 partial pooling"]
    G --> M["Location μ"]
    G --> S["Log-scale s"]
    M --> T["Student-t 주변 예측분포"]
    S --> T
    T --> X["T-LFC · T-LIC · T-CFS · 선택적 T-CSI"]
    T -. 학습 전용 OOF 의사잔차 .-> R["희소 후보 탐색 / temporal racing"]
    R -. 확인된 후보만 .-> D
```

### 2.1 Variable-wise Multi-scale Temporal Basis

각 변수 j의 전체 과거 이력을 W_j로 취급한다. 중심화된 값 기저 b̃_{jb}와 시차 기저 ψ_a(ℓ)를 사용한다.

$$
z_{t,j,a,b}=\sum_{\ell=0}^{L-1}\psi_a(\ell)\widetilde b_{jb}(x_{t-\ell,j}),\quad
u_{t,j,r}=\sum_{a,b}W_{j,r,a,b}z_{t,j,a,b}.
$$

기저: B-spline/hinge(값), lag B-spline/고정 다중 스케일(시차). 학습 fold의 전체 경로 분포 Q_j에 대해 필요시 u를 추가 중심화한다. 변수별 TCN 또는 patch encoder는 표현력 비교군이며, 다른 변수의 입력을 인코더에서 혼합하지 않아 변수 그룹 정체성을 보존한다. 비선형 TCN은 lag-basis의 정확한 시차별 항 분해를 보장하지 않으므로 시간별 설명은 CFS/CSI 등으로 전환한다.

다중 스케일은 1~5, 5~20, 20~120일을 초기 범위로 두되 최적 범위는 개발 창에서 선택. L=60/120/250, lag basis q=4/8/16, R=4/8/16을 초기 탐색값으로 사용.

### 2.2 Low-rank Lag-aware Interactions

$$
I^{(2)}_{jk,h,t}=\sum_{r=1}^{R}\alpha_{jk,h,r}u_{t,j,r}u_{t,k,r},\quad
I^{(3)}_{jkl,h,t}=\sum_{r=1}^{R}\alpha_{jkl,h,r}u_{t,j,r}u_{t,k,r}u_{t,l,r}.
$$

시차별 고밀도 커널 A(ℓ,m)를 직접 저장하지 않고 투영 기저의 곱으로 근사한다. 고차 항은 2차 이후에 희소 탐색으로 추가한다. Full은 더 높은 rank 또는 더 많은 후보를 허용하여 축소 편향을 검증한다. 원시 입력의 고차 비선형 관계를 명시적으로 학습하는 것이 목적이며 독립형 인코더만으로 모든 미래 변수의 구조적 인과관계를 식별할 수는 없다.

### 2.3 Regime- and horizon-dependent Signed Gate

$$
I_{jk,h,t}=\sum_r \left[\alpha^{(0)}_{jk,h,r}+\sum_m\gamma_{jk,h,r,m}\widetilde g_m(c_t^{-jk})\right]u_{t,j,r}u_{t,k,r}.
$$

g는 tanh로 bounded, fold별 참조를 기준으로 중심화. 필요시 2M 등 별도의 범위 제약을 둔다. c_t^{-jk}는 j,k와 그 파생변수 경로를 제외하고 cutoff 이전 정보만 인코딩한다. 서로 다른 lag projection r의 혼합계수가 시장 국면에 따라 변하면 유효 lag shape도 변화한다. 단일 스칼라 gate만 곱하면 시차 커널의 크기/부호만 달라질 수 있으므로 구분한다.

기본 상호작용과 context correction을 별도 ledger로 기록한다. context가 여러 변수를 포함하면 이를 순수 2차 효과라고 부르지 않고 명시적 맥락 블록 또는 실제 포함 변수 집합으로 표시한다. Q=⊗_j Q_j는 경로 단위 독립 참조로 시간 내 의존성은 보존하지만 변수 간 실제 상관은 제거한다. Q 아래에서의 정제와 관측 결합분포의 직교성·인과성은 다르다. 게이트가 복합 집합에 의존하면 해당 집합에 맞춰 정제하거나 별도 context ledger를 유지한다.

## 3. Forecast Heads와 목적 함수

### 3.1 Partial pooling

각 distribution parameter d∈{μ,s}와 horizon h에 대해

$$
\eta_{d,h}(X)=b_{d,h}+\sum_{S\in\mathcal S}\left(\overline F_{d,S}(X_S)+\Delta F_{d,S,h}(X_S)\right)+G_{d,h}(X),
$$

$$
\beta_{d,S,h}=\overline\beta_{d,S}+\delta_{d,S,h},\quad
\Omega_H=\sum_{d,S,h}\|\delta_{d,S,h}\|_2^2/(2\tau_{d,S}^2).
$$

공유와 horizon-specific 계수를 구분. Gaussian prior의 MAP 해석 가능. 완전 공유, 완전 독립, partial pooling의 matched 대조군. 목적별 공유/독립 기저 역시 검증한다. 모든 horizon의 대규모 신경망을 별도 학습하는 것이 기본은 아니다.

### 3.2 Student-t Location-Scale

$$
Y_{a,t,h}|\mathcal F_t\sim t_{\nu_h}(\mu_{a,t,h},\sigma_{a,t,h}),\quad
\mu=\eta_{\mu,h},\quad \sigma=\exp(\eta_{s,h}),\quad \nu_h=2+\operatorname{softplus}(d_h).
$$

수치적으로 log-scale 제한 혹은 softplus+epsilon을 별도 대조군으로 둔다(제한/비선형 링크의 XAI를 분리). ν>2는 수익률의 유한 분산 보장; σ는 scale이며 표준편차는 σ√(ν/(ν−2)). 이 모델에서 μ는 로그수익률 평균·중앙값이다. 가격 중앙값 P_t exp(μ), 상승확률 1−F_ν(−μ/σ), 수익률 분위수 μ+σF_ν^{-1}(q). Student-t 로그수익률을 지수화한 가격 기댓값은 일반적으로 무한하므로 기대 종가로 표시하지 않는다. 각 시계의 주변 예측구간은 결합 경로분포가 아니다.

$$
\ell_h=\log\sigma_h+\frac{\nu_h+1}{2}\log\left(1+\frac{(y_h-\mu_h)^2}{\nu_h\sigma_h^2}\right)
+\frac12\log(\nu_h\pi)+\log\Gamma(\nu_h/2)-\log\Gamma((\nu_h+1)/2).
$$

$$
\min_\theta \mathcal L=\sum_h w_h\frac{\sum_{a,t}m_{a,t,h}\ell_h}{\sum_{a,t}m_{a,t,h}}+
\lambda_H\Omega_H+\lambda_G\Omega_G+\lambda_2\Omega_2+\lambda_3\Omega_3+\lambda_L\Omega_L.
$$

m=유효 레이블 마스크, w_h 사전 설정한 task 가중치. Ω₂,Ω₃는 group shrinkage/계수 norm, Ω_L은 lag smoothness(예: 2차 차분), Ω_G는 gate 크기 제한. 목적별 return/risk 헤드의 NLL 공동 최적화는 mean과 scale의 상호 의존성을 고려한다. 점 예측 최우선일 때 MSE/Huber 추가 대조군(고정된 목적과 가중치) 및 독립 location 모델을 비교한다.

다중 horizon 타깃은 미래 수익률 구간을 공유하므로 NLL 가중합은 marginal/composite objective이며 독립 결합 likelihood가 아니다. 상승 확률은 우선 분포에서 직접 산출하고 별도 분류 헤드는 개선이 확인될 때만. 공유 파라미터 gradient cosine/norm, head별 성능 저하 동시 관측 시 PCGrad/CAGrad 후보만 실행. 가중합/독립 헤드로 충분하면 생략.

## 4. Residual-driven Temporal Interaction Discovery

Student-t location의 의사잔차:

$$
r_{t,h}=-\partial_{\mu}\ell_{t,h}=\frac{(\nu_h+1)(y_{t,h}-\mu_{t,h})}{\nu_h\sigma_{t,h}^2+(y_{t,h}-\mu_{t,h})^2}.
$$

각 후보 atom φ_m = ∏_{j∈S_m}ũ_{t,j,r_j} (또는 지역 window)와 fold 내부 가중치 ω_t에 대해

$$
A_{m,h}=\frac{|\sum_t\omega_t r_{t,h}\phi_m(X_t)|}{\sqrt{\sum_t\omega_t\phi_m(X_t)^2+\epsilon}}.
$$

이는 근사적인 loss 개선 방향 선별 점수이지 유의성 검정이 아니다. Student-t의 관측 location Hessian은 큰 잔차에서 음수가 될 수 있으므로 Newton gain에 그대로 사용하지 않는다. 양의 Fisher curvature, damped surrogate 또는 실제 validation gain을 사용한다. Risk head는 log-scale gradient를 별도로 사용할 수 있으며 location residual과 혼동하지 않는다.

### 4.1 탐색 절차

1. P1/P2로 주효과 및 2차 기준 모델을 구축. 시간 순서 OOF 예측과 레이블 만료 시점 확인.
2. 탐색 구간의 사전 관측 OOF 의사잔차에서 후보 atom을 chunk 단위 생성 및 점수화. 훈련 데이터의 in-sample 잔차 방식도 대조군.
3. 2차 top 후보를 확장하는 beam 탐색과 독립 3·4차 검색(초기 탐색 예산의 20% 예시)을 병행: 순수 XOR/국소 고차 누락 완화, 보장 아님.
4. 별도 시간 블록에서 예측 개선과 활성 표본 수·유효 날짜 수·시장 국면 반복성 확인. 모두 탈락해도 허용.
5. 선택된 후보와 기본 모델을 전체 admissible training fold로 재적합하고 복원/선택 변동을 측정. 미래 확증 구간으로 후보 선택 금지.

### 4.2 점수 연산 구현 예시

```python
from __future__ import annotations

import torch
from torch import Tensor

@torch.no_grad()
def interaction_scores(
    atoms: Tensor, target: Tensor, location: Tensor,
    scale: Tensor, df: Tensor, valid: Tensor,
    weight: Tensor | None = None, eps: float = 1e-8,
) -> Tensor:
    """Return [M,H] Student-t residual screening scores.

    atoms [N,M], target/location/scale/valid [N,H], df [H].
    weight [N,H]; nonnegative, fixed within a discovery fold.
    Call on candidate chunks. Assumes finite atoms and valid predictions.
    """
    valid = valid.bool() & torch.isfinite(target)
    y = torch.where(valid, target, location)
    error = y - location
    residual = (df + 1) * error / (
        df * scale.square() + error.square() + eps
    )
    w = valid.to(atoms.dtype)
    if weight is not None:
        w = w * weight.to(atoms.dtype)
    numerator = (atoms.T @ (w * residual)).abs()
    denominator = (atoms.square().T @ w).add(eps).sqrt()
    return numerator / denominator
```

O(NMH) 연산(일반 dense matmul 기준), 후보 C개 chunk 메모리 O(NC+NH+CH). 시계·헤드별 Top-K 병합. 낮은 표본/활성 날짜 수 필터, 후보별 fold hold-in/confirm 분할 및 다중 탐색의 과적합 관리. 위 코드는 핵심 예시이며 전체 프로덕션 패키지/학습 실행 결과가 아니다.

## 5. Fold cache 및 계산 효율

고정 값 기저는 일자×변수×기저 차원으로 캐싱한다. 윈도우는 인덱스/stride view 또는 batch gather; materialized 전체 입력 복제 금지. 학습 가능한 encoder projection, gate, 미분 결과는 파라미터 변경 시 무효화. fold ID, timestamp, source vintage, feature manifest, scaler/basis version, dtype, 코드 해시로 캐시 키 생성. 공통 거시자료는 동일 cutoff/변환일 때만 종목 간 공유.

| 예시 | 이론적 규모 |
|---|---:|
| p=40, L=120의 2차 변수·lag 조합 | C(40,2)×120² = 11,232,000 |
| 시차 기저 q=6의 조합 | C(40,2)×6² = 28,080 (400배 축소) |
| N=2,500, p=40, 값 기저 d_b=8, 윈도우 FP32 복제 | 384 MB |
| 일자별 FP32 고정 기저 | 3.2 MB |
| 40개 변수의 2/3/4차 조합 | 780 / 9,880 / 91,390 |
| pL=4,800 전체 Hessian FP32 | 92.16 MB/시점·시계 |
| 5개 시계 전체 Hessian | 460.8 MB/시점 |

MB는 십진, N을 윈도우 수와 관측일 수로 근사; 경계, gradient, optimizer, encoder 차원, I/O 제외. 실제 속도·VRAM 절감은 profiler로 측정. 캐시와 벡터화는 수치 parity 확보 시 표현력을 보존하지만, 낮은 rank/lag basis 및 희소 탐색은 표현력 손실 가능.

**Temporal racing**: 서로 다른 변동 국면을 포함하는 최소 2개 사전 정의 개발 창에서 4개 후보를 저 epoch/작은 rank로 평가; 상위 2개와 경계 후보(사전 예산 규칙)는 전체 예산/다른 개발 창으로 진출. 동일 기저·rank이면 checkpoint 연장, 아니면 full 재학습. 탈락 후보는 일부 무작위 재확인하여 누락률·저/고충실도 순위 Spearman을 측정. Full/T-Lite 동일 데이터·fold·seed·평가 지표 비교. 성능의 비열등 마진 및 비용 목표는 확증 test 전 결정(수치 임의 확정 금지).

## 6. T-CHIN-XAI

### 6.1 내재적 완전성

분해 가능한 location output f=μ=b+Σ_S F_S(X_S)+G(X). context G를 명시적으로 ledger에 포함한다. 고정 절편 또는 정상/유사 시장 이력 Q_eval에 대한 기준값 F_{S,0} 사용(동일 참조 내에서만 비교).

$$
D_S=F_S(X_S)-F_{S,0},\qquad \mathrm{TLIC}_{S,t,h}=D_S,
$$
$$
\mathrm{TLFC}_{j,t,h}=\sum_{S:j\in S}D_S/|S|,\qquad
\mu-\mu_0=\sum_j\mathrm{TLFC}_{j,t,h}+D_{context}.
$$

맥락 항을 실제 support 변수 집합으로 정제하면 해당 집합에 배분할 수 있다. 그 전에는 별도 ledger로 표시해 기본 pair에 gate 기여를 무조건 반씩 나누지 않는다. Q=⊗Q_j와 pure ANOVA 조건, context 전체 처리 등 가정이 충족될 때 해당 경로 그룹의 independent interventional Shapley와 일치한다. Conditional SHAP 또는 비선형 결합 출력에서 일반적으로 일치하지 않는다. log-scale에도 별도 LFC/LIC 적용: risk 기여는 로그 scale 단위.

### 6.2 시차 민감도 및 교차효과

$$
\mathrm{TCFS}_{j,\ell,t,h}=\frac{\partial\mu_{t,h}}{\partial x_{t-\ell,j}},\qquad
\mathrm{TCSI}_{jk,t}^{(h)}(\ell,m)=\frac{\partial^2\mu_{t,h}}{\partial x_{t-\ell,j}\partial x_{t-m,k}}.
$$

표준화 좌표/원단위, 미분 대상 μ와 s, 국면 게이트의 frozen vs full derivative 를 명시. 비매끄러운 모델 비교는 동일 표준화 크기 δ_j,δ_k에서 중앙 혼합차분:

$$
H^{FD}_{jk}=\frac{f_{++}-f_{+-}-f_{-+}+f_{--}}{4\delta_j\delta_k}.
$$

각 perturbation이 결합 지원 영역 내인지 검사. 입력 가격→이동평균·수익률·변동성 등 일관된 경로를 변경한 sensitivity는 파생 입력의 독립 변화와 구분한다. 시간 순서·거래 가능성 검증, 불가능한 시나리오는 NA 처리. 시간축 전체의 임의 셀 독립 조작은 실제 시장 개입이 아니며 설명 결과도 인과효과가 아니다. lag-wise LIC는 선형 명시적 basis 모델에서만 세부 항을 정확히 전개할 수 있다. 단순 pooled encoder의 gradient를 exact lag contribution으로 mislabeled하지 않는다.

### 6.3 가격 및 확률의 출력 변환

$$
D_S^{price}=P_t\frac{\exp\mu-\exp\mu_0}{\mu-\mu_0}D_S,
\qquad \widehat P_{t+h}^{(.5)}=P_t e^{\mu_0}+\sum_S D_S^{price}+D_{context}^{price}.
$$

Δμ=0은 도함수로 연속 확장. 기준과 단위를 명시. 상승 확률/분위수는 μ,s 등 비선형 결합에 대한 헤드 공간의 직선경로 적분(또는 두 경로의 대칭 배분)으로 완전성을 계산할 수 있으나 이는 선택한 배분 규칙이며 순수 ANOVA가 아니다. ν가 동적으로 변하면 경로에도 포함. 가격 설명은 동일 기준 가격·기업행동 정의에서만 수행. 결과는 금융 예측 함수 설명이지 시장 인과 설명이 아님.

### 6.4 운영 정책

- 모든 종목·시점·시계: 기준값, μ/s, T-LFC, 주요 T-LIC와 나머지 합, context ledger, model/ref version 저장.
- CFS: 표준 lag bucket별 집계 및 조회 시 상세 도함수.
- T-CSI: 선택된 변수 쌍/lag grid 또는 on-demand. 일부 고정 평가 표본에서는 전체 쌍을 검사해 링크·게이트 유발 교차효과 누락 방지.
- 모형별 정확도(재구성 오차)와 설명 복원·안정성(정답 DGP, 재학습, 시장 국면)을 분리. FP32/FP64 허용 오차는 스케일에 맞춰 설정.
- 독립 지표/실제 결합분포 참조 및 공통 Q_eval에서 시드·fold 간 설명 비교. 정확한 해석을 허용하지 않는 국면은 '불확실/표본 부족'으로 표시.
- SHAP 비교는 동일 예측함수, 참조, 단위, perturbation budget으로 고정 모델에 한정. TreeSHAP보다 항상 빠르다고 가정하지 않는다.

## 7. Prediction-first 모델 경로

**Panel 학습 우선:** F_θ(X_{a,t},e_a,h), asset/sector embedding이나 학습된 조건부 편차. 삼성전자만 15년×약 250일=3,750행(명목); 120일 horizon 윈도우는 강한 중첩. 다종목 관측치 수 증가가 독립 표본 수 증가와 동일하지 않음. 공유 유니버스/상장폐지 처리 및 공통 달력 분할 필수. 단일 vs panel 및 미관측 종목 holdout 비교. 종목 수 20/50/100은 데이터 확보 및 메모리에 따라 진행. GPU 12GB에 맞춰 batch 32~128/gradient accumulation 및 profiling.

**Distillation:** 기준 모델의 미래 누수 없는 teacher 예측으로 location/분포 목적의 KD 보조 손실(사전 명시)을 비교. 추론에서는 T-CHIN만 사용하되 교사 없는 학습과 독립 표기.

**Hybrid:** μ=μ_base+λ_h Δμ_TCHIN. 과거만 학습한 base의 OOF 예측을 보정 학습에 사용. 냉시작/학습-서빙 간 분포 차이 점검, λ는 개발 창에서 고정. 강력한 black box가 있는 경우 전체 LFC가 아닌 CHIN correction ledger만 내재적 설명; base 설명은 별도. 기본 모델, 단순 ensemble, hybrid, pure를 동등한 데이터·계산 예산으로 비교. 단순 baseline이 더 좋으면 baseline을 채택하는 것도 정당한 결과.

미래 변수들 자체의 동적 전이를 학습하려면 별도 보조 transition head를 선택 가능(예: 다음날 여러 지표 수익률). 미래 외생변수의 실제 관측값을 예측 입력에 사용하지 않으며 장기 recursive rollout은 기본 방식으로 채택하지 않는다. 직접 multi-horizon 예측과 비교하여 negative transfer 검증.

## 8. 실험 설계

### 8.1 분할과 선택

- 시간순 expanding/rolling로 훈련 → 내부 탐색(D) → 확인(D) → 미사용 확증(P). 학습 시점 t에서 사용 가능한 레이블은 t+h가 cutoff 이전에 끝나는 경우뿐. 최대 horizon 기준 purge 또는 horizon별 명시적 마스크. 하이퍼파라미터·데이터 선택 후 P 잠금.
- 날짜 교집합·거래일/시장 기준시각 통제. 겹치는 long-horizon 타깃은 독립 IID로 취급 금지. 날짜 블록 bootstrap/HAC 및 종목-일 의존성 고려. 비중첩 horizon 평가도 보조 보고; block length 민감도 평가.
- 사전 결정 primary(예: 1일/60일/120일의 역사 평균 대비 OOS R²와 NLL을 horizon별 보고); MAE/RMSE/CRPS/coverage 보조. 여러 시계의 raw loss 단순 평균은 단위/스케일 차이를 왜곡할 수 있으므로 비교 기준과 가중치를 고정.
- 거래 시뮬레이션은 체결 가능 시점·수수료·슬리피지·거래량과 turnover·시장 노출·MDD를 포함. 포트폴리오 성과는 모델 예측 정확도와 별도로 평가. 이는 모형 연구용 검증이며 투자 수익 보장 아님.

### 8.2 단계별 matched 비교

| 단계 | 모델/실험 | 검증 목적 |
|---|---|---|
| P0 | Random walk, historical mean, Elastic Net, ARIMAX/VAR, GARCH-t, LGBM/XGB lag, DLinear/TCN, PatchTST/iTransformer/TimeXer | 강한 baseline, 동일 입력·cutoff·기간·horizon |
| P1 | Temporal Additive | 변수별 비선형 시간 효과 |
| P2 | Lag-aware CHIN, 기존 CHIN+lag features, lag rank 4/8/16 | 구조적 시차 효과의 추가 예측력 |
| P3 | P2+signed gate vs static, gate rank-shape | 국면 의존 효과·동적 시차 |
| P4 | 완전 공유/독립/partial pooling, μ/s 분리 및 Student-t vs MSE | 다목적/분포 예측 |
| P5 | Residual discovery vs dense 3차, 독립 고차 탐색 | 예측 개선 및 null 위양성 |
| P6 | P2/P4 panel 비교, Pure/Distilled/Hybrid, Lite/Full | 데이터·구조·비용 효과 분리 |
| P7 | 고정 후보 XAI, refit, support 및 공통 SHAP 비교 | 설명 복원/안정성, 추가 cost |

Panel은 P1~P2부터 병행해 아키텍처와 데이터 효과를 혼동하지 않는다. Full 복원은 이미 조기 탈락한 후보를 자동으로 회복하지 않음을 인지. 최소 3개 seed는 pilot 기준; 확증 CI는 Monte Carlo 안정성 기반 반복수를 결정. RTX 4070 Ti 12GB 환경에서 먼저 프로파일링하고 GPU/벽시계 예산을 별도 설정한다.

### 8.3 합성 DGP (알려진 정답으로 검증)

예시 생성 모델: 공통 latent factor Z, 시계열 자기상관, regime R_t의 past-only 상태, cross-lag와 비선형 함수, fat-tail noise.

$$
y_{t,h}^*=\beta_h^\top z_t+\sum_r a_{r,h}(R_t)u_{j,t-\ell_r}u_{k,t-m_r}
+\delta_h\prod_{j\in S}v_{j,t-\ell_j}+\epsilon_{t,h}.
$$

독립 생성/상관 생성, 시차 부호 전환, regime별 유효 lag 이동, 순수 고차 XOR 유사 및 국소 4차, 공통요인의 허위 관계, 미래 구조 변화, null을 분리. 중첩된 장기 타깃의 실제 평가용 합성 데이터는 1-step return 경로를 생성 후 누적하여 시계 일관성을 확보하는 버전도 포함. R²≈0.03 / 0.5는 기존 자료의 약/강신호 참고값으로 noise scale을 Monte Carlo 보정하며 실제 achieved signal 기록. 정답 CSI가 0 근처이면 상관 대신 절대오차/null false positive. known ground-truth LIC, CFS, CSI의 복원 RMSE, 부호 정확도, lag peak 위치, top-k Jaccard, 선택 빈도. 예측 성능이 좋더라도 설명이 불안정하면 사용자에게 정밀한 설명 수치 노출 제한.

## 9. 운영 구현 및 수용 기준

권장 모듈:
```text
src/tchin/
  data/{calendar,point_in_time,features,dataset}.py
  model/{temporal_basis,encoder,interactions,regime,heads}.py
  train/{losses,discovery,walk_forward,racing}.py
  xai/{ledger,sensitivity,support,reference}.py
  evaluation/{forecast,calibration,bootstrap,backtest,synthetic}.py
  serving/{predict,registry,monitoring}.py
configs/{baseline,pure,lite,panel,hybrid}.yaml
tests/{test_leakage,test_basis,test_ledger,test_gradients,test_parity}.py
```

초기 설정: L=120, p=20~40개 그룹, B=32~128, lag basis 8, rank 8, shallow TCN 대조군, AdamW, μ/s 분리, ν_h 학습 전역 스칼라, 2차 기본. 3차/4차는 신호 검증 후. 조정 요구 없음: Full/Lite 모두 profiling.

수용 기준:
- 누수 테스트: available_at ≤ cutoff, label_end ≤ train cutoff. row/order 재현 및 fold cache 격리.
- 재현: config/hash/source snapshot/seed/clock/코드 버전, GPU warmup/sync, OOS 결과 manifest.
- 성능 우위: 사전 정의 baseline 대비 독립 P에서 horizon별 개선 및 CI; 없으면 채택 보류. Lite의 비열등 마진과 목표 비용은 개발 완료 전 사전 고정.
- 설명 완전성: 모든 항 + baseline/context = prediction (허용 오차), reference 일치; 미저장 잔여합 유지.
- 운영: daily batch inference, 데이터 지연·missing/stale rate·drift·실현 레이블 도착 후 calibration/GPU runtime 모니터링; failure 시 검증된 baseline fallback. 1/60/120일 성과를 실제 도착 시간에 맞춰 분리 모니터링.

## 10. 문헌 및 근거

내부 연구 초안 (새로운 T-CHIN 실험 아님):
- CHIN v2 구위모델 논문초안, 2026-12-10.
- CHIN v3.1-Lite: 계산 예산을 고려한 교사 없는 다목적 고차 상호작용 학습, 2026-12-13, 특히 §4~7.
- CHIN-XAI: 맥락 의존적 고차 상호작용 모형의 내재적 설명과 경로별 기여도 분해, 2026-12-13, 표 1 및 §IV~VII.

관련 연구:
1. Gasparrini, A. (2014). Modeling exposure-lag-response associations with distributed lag non-linear models. Statistics in Medicine, 33, 881–899. https://doi.org/10.1002/sim.5963
2. Lengerich et al. (2020). Purifying Interaction Effects with the Functional ANOVA. AISTATS. https://proceedings.mlr.press/v108/lengerich20a.html
3. Gu, Kelly & Xiu (2020). Empirical Asset Pricing via Machine Learning. Review of Financial Studies. https://doi.org/10.1093/rfs/hhaa009
4. Yu et al. (2020). Gradient Surgery for Multi-Task Learning. NeurIPS. https://arxiv.org/abs/2001.06782
5. Li et al. (2018). Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization. JMLR 18. https://jmlr.org/papers/v18/16-558.html
6. Lim et al. (2021). Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting. https://arxiv.org/abs/1912.09363
7. Liu et al. (2024). iTransformer: Inverted Transformers Are Effective for Time Series Forecasting. https://arxiv.org/abs/2310.06625
8. Wang et al. (2024). TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables. https://arxiv.org/abs/2402.19072
9. Sundararajan et al. (2017). Axiomatic Attribution for Deep Networks. https://proceedings.mlr.press/v70/sundararajan17a.html

본 문서는 구현 계획이다. 성능·설명 복원·계산 속도 우위는 실험으로 입증해야 하며, 모델의 논문 신규성 주장도 추가 문헌 검토가 필요하다. 인용 연구는 방법론적 연결을 뒷받침하며 T-CHIN 자체의 검증 근거가 아니다.
