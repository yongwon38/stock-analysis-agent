# src/tchin 지침

T-CHIN v2 모델 패키지(`src/tchin/`: 데이터·모델·학습·XAI·평가·서빙)와 그 config(`configs/`)·테스트
(`tests/test_*.py`) 작업 시 적용한다.

## 1. 기준 문서 (원문이 이 지침보다 우선)

- 명세: `docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md`
- 논문: `docs/research/tchin_v2/T-CHIN_v2_논문초안.pdf`
- 논문 텍스트 추출본(수정 없음): `docs/research/tchin_v2/T-CHIN_v2_논문초안.txt`
- 논문 수식(PDF에 이미지로 들어간 수식): `docs/research/tchin_v2/T-CHIN_v2_논문_수식.md`
- 요구사항 ID와 원문 인용: `docs/research/tchin_v2/REQUIREMENTS.md`

이 파일은 원문을 요약하지 않는다. 이 파일과 원문이 다르게 읽히면 **원문이 우선**한다.
아래 인용은 운영상 자주 놓치는 항목만 골라 둔 것이며, 여기 없는 요구사항도 모두 적용된다.
두 문서가 다른 부분은 합집합으로 적용하고(REQUIREMENTS.md의 `출처 차이:` 참조), 모순이면 임의로
고르지 말고 사용자에게 묻는다.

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

### horizon 집합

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

### "기대 종가" 금지

- **SPEC-§3.2-05**
> Student-t 로그수익률을 지수화한 가격 기댓값은 일반적으로 무한하므로 기대 종가로 표시하지 않는다.
- **PAPER-§4.3-02**
> Student-t 로그수익률의 지수변환 기댓값은 일반적으로 유한하지 않으므로 이를 기대 종가로 표시하지 않는다.

### 고차 탐색은 훈련 전용

- **PAPER-§3-02**
> 그림 1. 가법 상호작용 학습, 시계별 헤드 및 설명 경로. 고차 후보 탐색은 훈련 전용이며 운영 추론에서 실행하지 않는다.

### 정확성 테스트

- **PAPER-§8.2-05**
> 정확성 테스트는 point-in-time join, label purge, 기저 및 ledger 완전성, 미분-차분 일치, cache parity를 포함한다.
- **SPEC-§9-05**
> 누수 테스트: available_at ≤ cutoff, label_end ≤ train cutoff. row/order 재현 및 fold cache 격리.
- **SPEC-§9-09**
> 설명 완전성: 모든 항 + baseline/context = prediction (허용 오차), reference 일치; 미저장 잔여합 유지.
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
