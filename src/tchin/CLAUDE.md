# src/tchin 지침

T-CHIN v2 모델 패키지(`src/tchin/`: 데이터·모델·학습·XAI·평가·서빙)와 그 config(`configs/`)·테스트
(`tests/test_*.py`) 작업 시 적용한다.

## 1. 기준 문서 (원문이 이 지침보다 우선)

- 명세: `docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md`
- 논문: `docs/research/tchin_v2/T-CHIN_v2_논문초안.pdf`
- 논문 텍스트 추출본(수정 없음): `docs/research/tchin_v2/T-CHIN_v2_논문초안.txt`
- 논문 수식(PDF에 이미지로 들어간 수식): `docs/research/tchin_v2/T-CHIN_v2_논문_수식.md`
- 요구사항 ID와 원문 인용: `docs/research/tchin_v2/REQUIREMENTS.md`
- 후속 모델 RA-TCHIN v2.1(`src/tchin/ra/`, `configs/ra_tchin.yaml`)의 기준 문서. 이 패키지에는 아래 원문을 적용한다:
  - 명세: `docs/research/tchin_v2/RA-TCHIN_v2.1_개발및실험명세.md`
  - 논문: `docs/research/tchin_v2/RA-TCHIN_v2.1_논문초안.pdf` (추출본 `RA-TCHIN_v2.1_논문초안.txt`)
  - 요구사항 ID와 원문 인용: `docs/research/tchin_v2/REQUIREMENTS_RA.md`
- 후속 모델 HR-CHIN v1.0(`src/tchin/hr/`, `configs/hr_chin.yaml`)의 기준 문서. 이 패키지에는 아래 원문을 적용한다:
  - 명세: `docs/research/tchin_v2/HR-CHIN_v1.0_개발및실험명세.md`
  - 논문: `docs/research/tchin_v2/HR-CHIN_v1.0_논문초안.pdf`
  - 요구사항 ID와 원문 인용, 처리 상태: `docs/research/tchin_v2/REQUIREMENTS_HR.md`
- 후속 모델 STDF-Net v1.0(`src/tchin/stdf/`, `configs/stdf_net.yaml`)의 기준 문서. 이 패키지에는 아래 원문을 적용한다:
  - 명세: `docs/research/tchin_v2/STDF-Net_v1.0_개발및실험명세.md`
  - 논문: `docs/research/tchin_v2/STDF-Net_v1.0_논문초안.pdf`
  - 요구사항 ID와 원문 인용, 처리 상태: `docs/research/tchin_v2/REQUIREMENTS_STDF.md`
- 후속 모델 RB-HR-CHIN v1.0(`src/tchin/rb/`, `configs/rb_hr_chin.yaml`)의 기준 문서. 이 패키지에는 아래 원문을 적용한다:
  - 명세: `docs/research/tchin_v2/RB-HR-CHIN_v1.0_개발및실험명세.md`
  - 논문: `docs/research/tchin_v2/RB-HR-CHIN_v1.0_논문초안.pdf`
  - 요구사항 ID와 원문 인용, 처리 상태: `docs/research/tchin_v2/REQUIREMENTS_RB.md`

이 파일은 원문을 요약하지 않는다. 이 파일과 원문이 다르게 읽히면 **원문이 우선**한다.
아래 인용은 운영상 자주 놓치는 항목만 골라 둔 것이며, 여기 없는 요구사항도 모두 적용된다.
두 문서가 다른 부분은 합집합으로 적용하고(REQUIREMENTS.md의 `출처 차이:` 참조), 모순이면 임의로
고르지 말고 사용자에게 묻는다. 인용된 ID에 `출처 차이:` 상대 ID가 있으면 그 상대 ID도 합집합으로 적용한다
(아래 인용에 없는 상대 ID는 6절에 모아 둔다).

## 2. 원문과 다르게 해야 할 때

- 원문과 다르게 구현하는 유일한 경로는 `docs/research/tchin_v2/DEVIATIONS.md`다.
- 요구사항 ID, 원문(REQUIREMENTS.md 인용 그대로), 변경 내용, 이유를 적고 **사용자 승인 일자**를 받는다.
  승인 일자가 없는 항목은 무효이며, 승인 전에는 원문대로 구현한다.
- 생략·단순화·축소(예: horizon 일부만 구현, 테스트 일부 생략)도 변경이다. 같은 절차를 따른다.

## 3. 작업 절차

1. 구현 전에 REQUIREMENTS.md에서 해당 작업의 요구사항 ID를 모두 찾는다(영역 `data`/`model`/`train`/
   `xai`/`eval`/`serving` 및 `출처 차이:`로 연결된 상대 문서 ID 포함).
2. 코드와 테스트에 근거 ID를 주석으로 남긴다.
   ```python
   # REQ: SPEC-§1.2-03, PAPER-§2.2-01
   ```
3. 작업 끝에 `spec-fidelity-reviewer` 에이전트(읽기 전용)를 호출해 원문 충실도를 검사받는다.
4. 원문과 다른 점이 발견되면 2절 절차(`DEVIATIONS.md` + 사용자 승인)를 따른다.

## 4. 항상 의식할 요구사항 (ID + 원문 그대로)

### point-in-time · 한국/미국 날짜 조인

- **SPEC-§1.2-01**
> 각 관측치에 event_time, available_at, source_id, vintage, asset, value를 보관.
- **SPEC-§1.2-02**
> 예측 cutoff τ 이하에서만 as-of join.
- **SPEC-§1.2-03**
> 한국과 미국의 날짜를 그대로 조인하지 않는다. 동일 날짜 미국 장 마감 정보는 한국 장 마감 시점에 미래일 수 있다.
- **PAPER-§2.2-02**
> 날짜 기준 단순 병합 대신 available_at ≤ cutoff인 자료를 사용한다.
- **SPEC-§1.2-05**
> 무제한 forward-fill 및 미래 방향 보간 금지.

### 학습 fold 안에서만 적합

- **SPEC-§1.2-06**
> 학습 fold로만 스케일러·winsorization 기준·기저 중심화·시장 상태 인코더·참조분포를 적합. 테스트 수정 금지.
- **PAPER-§2.2-04**
> 스케일·winsorization·기저·참조분포는 각 훈련 fold 안에서만 적합한다.

### 예측 시점 · horizon 집합

- **SPEC-§1-01**
> 예측 시점 τ는 예컨대 한국거래소 당일 장 마감 직후로 고정한다.

- **SPEC-§1-02**
> 대상 자산 a(초기 삼성전자, 후속 다종목), 거래일 t, lookback L, 변수 그룹 수 p, forecast horizon h∈H={1,5,20,60,120}를 정의한다. 60·120거래일은 약 3·6개월의 근사다.
- **PAPER-§2.1-01**
> 자산 a, 거래일 t, 실제 예측 시점 τ, 과거 L일, 변수 그룹 p, 시계 집합 H={1,5,20,60,120}을 정의한다. 60·120 거래일은 약 3·6개월의 근사다.

### 확증 구간 잠금

- **SPEC-§8.1-01**
> 시간순 expanding/rolling로 훈련 → 내부 탐색(D) → 확인(D) → 미사용 확증(P).
- **SPEC-§8.1-04**
> 하이퍼파라미터·데이터 선택 후 P 잠금.
- **PAPER-§7.2-02**
> Expanding/rolling dev 창에서 후보를 선택한 뒤 확증 기간을 잠근다.
- **SPEC-§4.1-06**
> 미래 확증 구간으로 후보 선택 금지.

### baseline 채택 허용

- **SPEC-§7-14**
> 단순 baseline이 더 좋으면 baseline을 채택하는 것도 정당한 결과.
- **PAPER-§7.1-06**
> 강한 baseline이 우수하면 해당 모델을 채택하는 것도 연구 결과다.
- **SPEC-§9-07**
> 성능 우위: 사전 정의 baseline 대비 독립 P에서 horizon별 개선 및 CI; 없으면 채택 보류.

### 예측 분포 표시 ("기대 종가" 금지, 주변 분포, scale, 상승확률)

- **SPEC-§3.2-05**
> Student-t 로그수익률을 지수화한 가격 기댓값은 일반적으로 무한하므로 기대 종가로 표시하지 않는다.
- **PAPER-§4.3-02**
> Student-t 로그수익률의 지수변환 기댓값은 일반적으로 유한하지 않으므로 이를 기대 종가로 표시하지 않는다.
- **PAPER-§4.3-03**
> 시계별 주변 분위수는 동시에 성립하는 경로 구간을 의미하지 않는다.
- **PAPER-§4.3-04**
> 결합 경로가 필요하면 별도 누적 증분 분포를 연구한다.
- **SPEC-§3.2-06**
> 각 시계의 주변 예측구간은 결합 경로분포가 아니다.
- **PAPER-§4.2-02**
> 예측 log-scale과 scale은 서로 다른 척도이며 σ는 표준편차가 아니다.
- **SPEC-§3.2-13**
> 상승 확률은 우선 분포에서 직접 산출하고 별도 분류 헤드는 개선이 확인될 때만.

### 고차 탐색은 훈련 전용

- **PAPER-§3-02**
> 그림 1. 가법 상호작용 학습, 시계별 헤드 및 설명 경로. 고차 후보 탐색은 훈련 전용이며 운영 추론에서 실행하지 않는다.
- **SPEC-§2-01**
> flowchart TD
>     A["X: B × L × d / mask · age"] --> B["고정 값 기저 캐시 + 변수별 다중 시차 기저/TCN"]
>     B --> C["변수별 경로 중심화 / 저랭크 투영"]
>     C --> D["주효과 + 2차 시차 상호작용 + 선택적 고차 atom"]
>     A --> E["과거 기반 시장 국면 인코더 / 마스킹"]
>     E --> F["Signed lag-mixture gate"]
>     F --> D
>     D --> G["공유 + horizon별 partial pooling"]
>     G --> M["Location μ"]
>     G --> S["Log-scale s"]
>     M --> T["Student-t 주변 예측분포"]
>     S --> T
>     T --> X["T-LFC · T-LIC · T-CFS · 선택적 T-CSI"]
>     T -. 학습 전용 OOF 의사잔차 .-> R["희소 후보 탐색 / temporal racing"]
>     R -. 확인된 후보만 .-> D
- **PAPER-§3-01**
> 다변량 이력 X
> L × d, cutoff와 마스크
> 변수별 Temporal basis
> 고정 기저 캐시 · 저랭크 투영
> 국면 인코더 및 Signed gate
> pair 마스킹 · 동적 lag 혼합
> Temporal CHIN Core
> 주효과 · 저랭크 2차 · 희소 고차 상호작용
> 잔차 기반 탐색
> OOF · 훈련 전용
> 시계별 partial pooling 및 μ / log-scale 헤드
> 공유 효과 + 시계 특화 · Student-t 분포
> 다중 시계 출력
> 1 / 5 / 20 / 60 / 120 거래일
> T-CHIN-XAI
> LFC / LIC / CFS / CSI
- **SPEC-§7-09**
> 추론에서는 T-CHIN만 사용하되 교사 없는 학습과 독립 표기.

### 캐시 · 벡터화

- **SPEC-§5-03**
> 학습 가능한 encoder projection, gate, 미분 결과는 파라미터 변경 시 무효화.
- **SPEC-§5-15**
> 캐시와 벡터화는 수치 parity 확보 시 표현력을 보존하지만, 낮은 rank/lag basis 및 희소 탐색은 표현력 손실 가능.
- **PAPER-§5.2-09**
> 동일 계산의 벡터화는 수치 parity가 유지되면 표현력 손실이 없으나, rank·기저 수·희소 후보 축소는 편향을 유발할 수 있다.

### XAI 미분 기록 · 가격 설명 · 표시

- **PAPER-§6.2-02**
> 중앙 혼합차분과 자동미분을 비교하고 표준화 단위, lag, 예측 시계, 출력 헤드, 게이트 고정 여부를 기록한다.
- **SPEC-§6.2-02**
> 표준화 좌표/원단위, 미분 대상 μ와 s, 국면 게이트의 frozen vs full derivative 를 명시.
- **SPEC-§6.2-03**
> 비매끄러운 모델 비교는 동일 표준화 크기 δ_j,δ_k에서 중앙 혼합차분:
- **PAPER-§6.3-01**
> Δμ=0인 경우 도함수로 연속 확장하며 동일 가격·참조 정의에서 기준 가격과 모든 항의 합을 보존한다.
- **SPEC-§6.3-05**
> 가격 설명은 동일 기준 가격·기업행동 정의에서만 수행.
- **PAPER-§6.3-02**
> 상승 확률, 분위수 등 비선형 출력은 헤드 공간 경로 적분 또는 대칭 분해로 기여를 배분할 수 있으나 순수 ANOVA나 고유 인과효과는 아니다.
- **SPEC-§6.3-06**
> 결과는 금융 예측 함수 설명이지 시장 인과 설명이 아님.
- **SPEC-§6.4-01**
> 모든 종목·시점·시계: 기준값, μ/s, T-LFC, 주요 T-LIC와 나머지 합, context ledger, model/ref version 저장.
- **PAPER-§6.3-04**
> 설명 복원이 불안정하면 정확한 숫자 노출보다 집계·불확실 안내를 우선한다.

### 평가 지표 (명세·논문 합집합, 시계별)

- **SPEC-§8.1-09**
> 사전 결정 primary(예: 1일/60일/120일의 역사 평균 대비 OOS R²와 NLL을 horizon별 보고); MAE/RMSE/CRPS/coverage 보조.
- **PAPER-§7.2-05**
> OOS R², MAE/RMSE, Directional Accuracy/MCC, NLL/CRPS, 구간 coverage/PIT를 예측 시계별로 기록한다.

### 정확성 테스트

- **PAPER-§8.2-05**
> 정확성 테스트는 point-in-time join, label purge, 기저 및 ledger 완전성, 미분-차분 일치, cache parity를 포함한다.
- **SPEC-§9-05**
> 누수 테스트: available_at ≤ cutoff, label_end ≤ train cutoff. row/order 재현 및 fold cache 격리.
- **SPEC-§9-09**
> 설명 완전성: 모든 항 + baseline/context = prediction (허용 오차), reference 일치; 미저장 잔여합 유지.
- **PAPER-§6.1-07**
> 기본 항과 context의 차이를 모두 포함해야 완전성이 성립한다.
- **SPEC-§9-01** (권장 모듈 중 테스트 파일)
> tests/{test_leakage,test_basis,test_ledger,test_gradients,test_parity}.py

### 재현성 기록

- **SPEC-§9-06**
> 재현: config/hash/source snapshot/seed/clock/코드 버전, GPU warmup/sync, OOS 결과 manifest.
- **PAPER-§재현성-03**
> 별도 개발 명세의 모듈 계약 및 실험 표에 따라 로그, config, seed, 코드·자료 버전, 평가 cutoff와 참조분포를 기록한다.
- **PAPER-§재현성-04**
> 제안된 수치에서 목표값·예시·기존 자료 결과를 혼용하지 않는다.

## 5. 환경 메모

- GPU: 이 PC는 RTX 4070 Ti 12GB다. 관련 원문:
  - **PAPER-§8.2-01**
> RTX 4070 Ti 12GB 환경에서 L=60/120/250, rank=4/8/16, lag basis=4/8/16, 초기 20~40 그룹, batch 32~128의 경량 후보부터 프로파일링한다.
  - **PAPER-§8.2-03**
> 이는 초기 제안값이며 측정된 리소스 사용량은 아니다.
- 배치 (2026-12-19 사용자 결정: 원문 SPEC-§9-01 배치(src/tchin/, configs/, tests/)를 따름). 패키지는
  `src/tchin/`, 실험 config는 `configs/`, 테스트는 `tests/` 바로 아래에 원문 이름 그대로 둔다.
  - **SPEC-§9-01**
> 권장 모듈:
> ```text
> src/tchin/
>   data/{calendar,point_in_time,features,dataset}.py
>   model/{temporal_basis,encoder,interactions,regime,heads}.py
>   train/{losses,discovery,walk_forward,racing}.py
>   xai/{ledger,sensitivity,support,reference}.py
>   evaluation/{forecast,calibration,bootstrap,backtest,synthetic}.py
>   serving/{predict,registry,monitoring}.py
> configs/{baseline,pure,lite,panel,hybrid}.yaml
> tests/{test_leakage,test_basis,test_ledger,test_gradients,test_parity}.py
- 실험 결과 manifest·산출물: 원문은 저장 위치를 정하지 않는다. 프로젝트 설계로 `experiments/<run_id>/`에
  두고, 대용량 산출물은 `experiments/<run_id>/artifacts/`(git 제외)에 둔다. 원문 변경이 아니다.
- 백테스트 두 가지 (2026-12-19 사용자 결정: 둘 다 둠). `src/tchin/evaluation/backtest.py`는 SPEC-§9-01
  원문 모듈로, 모형 연구용 평가다(예측 성능과 거래 성과를 분리해 평가). `trading/backtest/`는 단계 S1의
  매매 규칙 시뮬레이션으로 프로젝트 설계다(`trading/CLAUDE.md` 4절). 두 경로 모두 아래 원문을 적용한다.
  - **SPEC-§8.1-12**
> 포트폴리오 성과는 모델 예측 정확도와 별도로 평가.
  - **SPEC-§8.1-13**
> 이는 모형 연구용 검증이며 투자 수익 보장 아님.
  - **PAPER-§7.2-06**
> 거래비용·슬리피지·실제 체결 가능성·turnover를 반영한 경제 지표는 별도 검증한다.
- 한글 경로: 저장소가 한글 경로 아래에 있다. `pip install -e .`, 일반 `uv sync`/`uv run` 금지
  (루트 CLAUDE.md "환경 설정" 참조). 파일은 UTF-8로 읽고 쓰며, 경로는 항상 따옴표로 감싼다.
- 테스트: `PYTHONPATH=. .venv/Scripts/python.exe -m pytest <경로> -q -p no:cacheprovider`.
  테스트에서 실제 증권사·DB API를 호출하지 않는다.
- 숫자(성능·지표)는 코드로 계산한 값만 보고한다. 추정치를 결과처럼 쓰지 않는다(루트 CLAUDE.md 절대
  원칙 4. 관련 원문: 4절의 **PAPER-§재현성-04**).

## 6. 출처 차이 상대 항목 (합집합 적용, ID + 원문 그대로)

위에서 인용·언급한 ID의 `출처 차이:` 상대 ID 가운데 위에 없는 항목이다(상대의 상대 포함). 위 항목과
합집합으로 모두 적용한다.

- **SPEC-§0-03**
> 최우선 기준은 **독립적인 미래 기간에서의 예측 성능**이다.
- **SPEC-§0-14**
> 이는 기존 야구 실험 결과이며 T-CHIN 실측이 아니다.
- **SPEC-§1.2-04**
> 휴장/발표 간격은 최신 관측값과 age/mask를 사용하되, 반복된 값의 수익률을 실제 0수익률로 오인하지 않는다.
- **SPEC-§2.1-08**
> L=60/120/250, lag basis q=4/8/16, R=4/8/16을 초기 탐색값으로 사용.
- **SPEC-§3.2-03**
> ν>2는 수익률의 유한 분산 보장; σ는 scale이며 표준편차는 σ√(ν/(ν−2)).
- **SPEC-§4.1-02**
> 탐색 구간의 사전 관측 OOF 의사잔차에서 후보 atom을 chunk 단위 생성 및 점수화. 훈련 데이터의 in-sample 잔차 방식도 대조군.
- **SPEC-§5-01**
> 고정 값 기저는 일자×변수×기저 차원으로 캐싱한다.
- **SPEC-§5-19**
> Full/T-Lite 동일 데이터·fold·seed·평가 지표 비교.
- **SPEC-§5-20**
> 성능의 비열등 마진 및 비용 목표는 확증 test 전 결정(수치 임의 확정 금지).
- **SPEC-§6.3-02**
> Δμ=0은 도함수로 연속 확장. 기준과 단위를 명시.
- **SPEC-§6.3-03**
> 상승 확률/분위수는 μ,s 등 비선형 결합에 대한 헤드 공간의 직선경로 적분(또는 두 경로의 대칭 배분)으로 완전성을 계산할 수 있으나 이는 선택한 배분 규칙이며 순수 ANOVA가 아니다.
- **SPEC-§6.4-03**
> T-CSI: 선택된 변수 쌍/lag grid 또는 on-demand. 일부 고정 평가 표본에서는 전체 쌍을 검사해 링크·게이트 유발 교차효과 누락 방지.
- **SPEC-§6.4-06**
> 정확한 해석을 허용하지 않는 국면은 '불확실/표본 부족'으로 표시.
- **SPEC-§7-07**
> GPU 12GB에 맞춰 batch 32~128/gradient accumulation 및 profiling.
- **SPEC-§8.1-11**
> 거래 시뮬레이션은 체결 가능 시점·수수료·슬리피지·거래량과 turnover·시장 노출·MDD를 포함.
- **SPEC-§8.2-12**
> RTX 4070 Ti 12GB 환경에서 먼저 프로파일링하고 GPU/벽시계 예산을 별도 설정한다.
- **SPEC-§8.3-08**
> 예측 성능이 좋더라도 설명이 불안정하면 사용자에게 정밀한 설명 수치 노출 제한.
- **SPEC-§9-02**
> 초기 설정: L=120, p=20~40개 그룹, B=32~128, lag basis 8, rank 8, shallow TCN 대조군, AdamW, μ/s 분리, ν_h 학습 전역 스칼라, 2차 기본.
- **SPEC-§9-08**
> Lite의 비열등 마진과 목표 비용은 개발 완료 전 사전 고정.
- **PAPER-§초록-17**
> 예측 성능
> 독립 미래 기간의 성능을 우선하며 단순 기준 모형의 승리도 허용
- **PAPER-§1.1-07**
> 표 1. CHIN-XAI 초안 [3] 표 1에 수록된 기존 야구 합성 실험 결과. T-CHIN 또는 신규 금융 결과가 아니다.
- **PAPER-§2.2-03**
> 관측시간·발표시간·vintage, 결측 mask, stale age를 함께 저장한다.
- **PAPER-§5.1-06**
> OOF 의사잔차를 구축하는 시간 블록과 후보 확인 블록을 분리하고 test를 선택에 사용하지 않는다.
- **PAPER-§5.2-08**
> 원시 관측치의 고정 기저와 인덱스만 fold별 캐시하고 학습 가능한 투영이나 gate는 파라미터 변경 시 무효화한다.
- **PAPER-§5.3-04**
> Full의 표현력 이득과 Lite 비열등성, 실제 end-to-end 학습 및 탐색 비용을 각각 측정한다.
- **PAPER-§6.3-03**
> T-LFC/주요 LIC 및 잔여합은 전수 저장하고 T-CSI는 선택된 쌍의 on-demand 계산을 기본으로 한다.
- **PAPER-§7.2-07**
> 비용과 성능의 Pareto 비교, 사전 정의한 비열등 마진과 확증 절차를 사용한다.
- **PAPER-§7.2-08**
> 투자 수익을 보장하거나 실제 높은 R²를 전제하지 않는다.
