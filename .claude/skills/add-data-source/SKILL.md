---
name: add-data-source
description: Use when adding a new explanatory variable or data source (peer stock, ETF, macro indicator, commodity, fundamentals) to the market data lake or the T-CHIN feature set.
---

# add-data-source

새 설명변수·데이터 소스 추가 절차. 데이터 코드 수정 후에는 `run_leakage_tests.py` hook이 누수·데이터 계약
테스트를 자동 실행한다(hook을 우회하지 않는다).

**방법론 기준:** point-in-time, `available_at`, 한국·미국 날짜 정렬, 결측·forward-fill, 변환, fold 내 적합
규칙은 `docs/research/tchin_v2/REQUIREMENTS.md`의 아래 ID 항목(원문 인용)을 그대로 적용한다. 이 skill은
그 내용을 요약하지 않는다. 인용된 ID에 `출처 차이:` 상대 ID가 있으면 그 상대 ID도 합집합으로 적용한다.
원문과 다르게 해야 하면 `docs/research/tchin_v2/DEVIATIONS.md` + 사용자 승인.

핵심 원문 (그 밖의 항목도 모두 적용):
- **SPEC-§1.2-02**
> 예측 cutoff τ 이하에서만 as-of join.
- **SPEC-§1.2-03**
> 한국과 미국의 날짜를 그대로 조인하지 않는다. 동일 날짜 미국 장 마감 정보는 한국 장 마감 시점에 미래일 수 있다.
- **PAPER-§2.2-02**
> 날짜 기준 단순 병합 대신 available_at ≤ cutoff인 자료를 사용한다.

## 절차

- [ ] **출처·라이선스·이용 가능 시각 조사.** 제공처, 이용 약관·라이선스, 비용, 커버리지 기간, 발표 시각과
      시간대, 공표 지연, vintage(수정 이력) 제공 여부를 조사해 기록한다.
  - 원문 항목: SPEC-§1.2-09, PAPER-§2.2-06, 변수 그룹별 주의사항 SPEC-§1.1-01 ~ SPEC-§1.1-07와 논문 표의
    상대 행 PAPER-§2.1-08 ~ PAPER-§2.1-11(합집합. 논문 행은 명세에 없는 주의점을 담는다):
    - **PAPER-§2.1-08**
> 자체/동종
> 삼성전자, 하이닉스, NVDA, AMD, TSMC
> OHLCV, 수익률, 수급; 거래소별 시각·휴장
    - **PAPER-§2.1-09**
> ETF/시장
> SOXX, SMH, SOXL, SPY, QQQ, KOSPI
> 레버리지 일일 특성, 공통 시장요인
    - **PAPER-§2.1-10**
> 거시 및 심리
> USD/KRW, DXY, VIX, 금리차, Fear & Greed
> 수준·차분·공개 시각·revision
    - **PAPER-§2.1-11**
> 원자재/산업
> WTI, 금, 구리, DRAM, NAND, 실적
> 선물 롤 및 시점별 공시; 자료 확보 검증
  - API 키가 필요하면 `.env.example`에 변수 이름만 추가하고 값은 `.env`/GitHub Secrets에만 둔다.
- [ ] **`available_at` 정의.** 각 관측치가 실제로 이용 가능해지는 시각을 시간대 포함으로 정의한다.
      보관 필드와 as-of 규칙은 SPEC-§1.2-01, SPEC-§1.2-02, SPEC-§1.2-03, PAPER-§2.1-02, PAPER-§2.2-01,
      PAPER-§2.2-02, PAPER-§2.2-03 항목을 그대로 적용한다. 기존 행 스키마의 `available_at` 필드
      (`services/data_gateway/market_data_lake/schemas.py`)를 사용한다.
- [ ] **provider 작성 (기존 `market_data_lake` 패턴).**
  - 기반 클래스: `services/data_gateway/market_data_lake/providers/base_wide_provider.py`
    (`WideMarketDataProvider`), 참고 구현: `yfinance_wide_provider.py`, `pykrx_wide_provider.py`,
    `kis_wide_provider.py`, `free_history_provider.py` (같은 `providers/` 폴더)
  - 생성 연결: `services/data_gateway/market_data_lake/factory.py`
  - provider 테스트: `tests/unit/test_*_wide_provider.py` 패턴으로 추가. 테스트에서 실제 외부 API를 호출하지
    않고 응답을 모킹한다.
  - 시세 provider의 KIS 클라이언트·기본 도메인을 주문 코드에서 재사용하지 않는다(`trading/CLAUDE.md` 1절).
- [ ] **asset registry 등록.** 새 자산을 `services/data_gateway/market_data_lake/asset_registry.py`
      (`default_assets()`)에 등록하고 batch 구성을 확인한다. 유니버스 관련 항목 SPEC-§1.2-07,
      PAPER-§2.2-05를 그대로 적용한다.
- [ ] **feature manifest 갱신.** 아래 원문대로 feature manifest에 기록한다.
  - **SPEC-§1.1-10**
> 원시 값, 파생변수, 계산 창, 시각, 출처, 결측 규칙을 feature manifest로 관리한다.
  - 그룹·feature 수 구분과 가격 정의:
    - **SPEC-§1-04**
> 각 그룹에는 원시 지표, 파생변수·결측 마스크가 들어갈 수 있다. p는 설명상 그룹 수이며 구현의 실제 feature 수 d와 구분한다.
    - **SPEC-§1-05**
> 조정가격 기준 수익률과 실제 명목 종가는 기업행동(배당·분할 등)이 있을 때 다르므로 가격 정의를 문서화하고, 원화 명목 종가를 원하면 기업행동 및 당시 알려진 조정 정보를 명시적으로 처리한다.
  - 변환·결측 관련 원문 항목: SPEC-§1.1-08, SPEC-§1.1-09, SPEC-§1.2-04, SPEC-§1.2-05,
      PAPER-§2.1-03, PAPER-§2.1-04, PAPER-§2.1-05, SPEC-§5-05, SPEC-§7-16. 스케일러 등 적합 대상이면
      SPEC-§1.2-06, PAPER-§2.2-04를 그대로 적용한다.
- [ ] **품질검사·누수 테스트.**
  - 품질검사: `services/data_gateway/market_data_lake/data_quality.py`(`validate_raw_rows`)에 새 소스가
    통과하는지 확인하고, 필요한 검사를 추가한다.
  - 테스트 실행 (hook과 같은 대상):
    `PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/test_leakage.py tests/integration/test_market_data_quality.py -q -p no:cacheprovider`
    와 `tests/unit` 전체.
    `tests/test_leakage.py`(SPEC-§9-01 원문 위치)는 아직 없으며 만들 대상이다. 생기기 전에는 있는 테스트
    (`tests/integration/test_market_data_quality.py`)만 실행하고, 누수 테스트 부재는 통과가 아니라 공백(gap)으로
    보고한다.
    누수 테스트 범위는 SPEC-§9-05, PAPER-§8.2-05 항목을 그대로 적용한다.
- [ ] **leakage-auditor 호출.** `leakage-auditor` 에이전트에 provider, `available_at` 정의, registry·manifest
      변경, 테스트 결과를 넘겨 감사받는다(통과/조건부/실패).

## 완료 조건

- 출처·라이선스·이용 가능 시각 조사 결과가 기록되어 있다.
- 모든 새 행에 `available_at`이 채워지고, 한국·미국 날짜를 직접 조인하는 코드가 없다(SPEC-§1.2-03).
- provider, asset registry, feature manifest가 갱신되고 provider 단위 테스트가 실 API 없이 통과한다.
- 품질검사와 누수·데이터 계약 테스트가 통과한다. 누수 테스트 파일이 없으면 통과로 쓰지 않고 공백(gap)으로
  보고한다.
- `leakage-auditor` 판정이 통과(또는 조건부 항목 해결)이다.

## 출처 차이 상대 항목 (합집합 적용, ID + 원문 그대로)

위에서 인용·언급한 ID의 `출처 차이:` 상대 ID 가운데 위에 없는 항목이다(상대의 상대 포함). 위 항목과
합집합으로 모두 적용한다.

- **SPEC-§9-09**
> 설명 완전성: 모든 항 + baseline/context = prediction (허용 오차), reference 일치; 미저장 잔여합 유지.
- **PAPER-§2.1-06**
> 1일 수익률, 60·120일 누적 수익률을 직접 예측하며 외생변수 미래 관측을 입력으로 사용하지 않는다.
- **PAPER-§6.1-07**
> 기본 항과 context의 차이를 모두 포함해야 완전성이 성립한다.
