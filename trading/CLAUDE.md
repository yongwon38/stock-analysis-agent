# trading 지침

매매 계층(`signals/` 예측→매수·매도 의견, `backtest/` 시뮬레이션, `risk/` 한도·킬스위치, `broker/` KIS
어댑터) 작업 시 적용한다. 아래 운영 규칙은 프로젝트 설계 결정이다(설계 문서
`docs/superpowers/specs/2026-12-19-tchin-trading-guidance-design.md` §5·§7.3). 거래 시뮬레이션에 관한
T-CHIN 원문 요구사항은 4절에 ID + 원문 그대로 인용한다.

작업 전 `config/stage.yaml`의 현재 단계를 확인한다. 단계 상향은 사용자만 한다. 단계에 맞지 않는 작업
(예: S0·S1에서 실주문 경로 구현)은 먼저 사용자에게 확인한다.

## 1. 브로커: paper / live 분리

- `trading/broker/`는 같은 인터페이스를 가진 `PaperBroker`와 `LiveBroker` 두 구현으로 나눈다.
  - `PaperBroker`: KIS 모의투자 도메인 `openapivts.koreainvestment.com:29443`
  - `LiveBroker`: KIS 실전 도메인 `openapi.koreainvestment.com:9443`
- 실전 도메인 문자열은 `LiveBroker` 한 곳에만 둔다. 다른 모듈·설정 기본값·테스트에 쓰지 않는다.
- 주의: 기존 시세 수집 코드 `services/data_gateway/market_data_lake/providers/kis_wide_provider.py`와
  `services/data_gateway/market_data_lake/providers/kis_night_futures_provider.py`는 `KIS_BASE_URL`이 없으면
  실전 도메인을 기본값으로 쓴다. 주문 코드는 이 기본값·클라이언트를 재사용하지 않는다. 주문 경로의
  기본값은 언제나 paper다.

## 2. 실계좌 주문의 3중 조건 (코드로 강제)

실계좌 주문은 아래 세 조건이 **모두** 참일 때만 나간다. 하나라도 거짓이거나 읽을 수 없으면 `PaperBroker`로
가거나 주문을 거부한다.

1. `config/stage.yaml`의 `stage`가 S3 이상
2. 환경변수 `TRADING_MODE=live` (미설정·다른 값이면 paper)
3. 킬스위치 해제 상태 — DB 플래그와 로컬 파일 `config/KILL_SWITCH` 중 **하나라도** 정지면 정지.
   파일이 존재하면 정지 상태다. DB를 읽을 수 없으면 정지로 간주한다.

이 검사는 주문 직전 매번 수행한다(프로세스 시작 시 한 번만 읽고 캐시하지 않는다).

## 3. 위험 한도와 주문 기록

- 위험 한도는 `config/risk_limits.yaml`에서만 읽는다(코드 상수·환경변수로 덮어쓰지 않는다):
  `max_daily_loss_pct`, `max_position_weight_pct`, `max_order_value_krw`, `max_orders_per_day`,
  `allowed_symbols`, `s3_capital_krw`.
- 현재 모든 값이 `null`이다(사용자가 S2 시작 전 입력). **값이 `null`이거나 파일을 읽을 수 없으면 주문을
  거부한다.** 기본값을 임의로 채우지 않는다.
- 한도 초과 시: 주문 거부 + 매매 정지 + 알림.
- 주문 전 사전검사(pre-trade check: 3중 조건, 한도, 허용 종목, 잔고)를 통과한 주문만 보낸다.
- 주문 후 주문·체결·거부 사유·모델 버전·예측 시점을 DB에 기록한다. 거부된 주문도 기록한다.
- 이상 징후(데이터 결측, drift, 한도 초과, 예측 실패) 시 기본 동작은 매매 정지 또는 baseline fallback이다.
  baseline fallback 관련 원문 **SPEC-§9-10**:
> 운영: daily batch inference, 데이터 지연·missing/stale rate·drift·실현 레이블 도착 후 calibration/GPU runtime 모니터링; failure 시 검증된 baseline fallback.
- 위험관리·실전 주문 코드와 `config/` 보호 파일은 hook이 차단하거나 수정마다 사용자 확인을 요구한다.
  hook을 우회하지 않는다.

## 4. 백테스트 규칙

백테스트는 두 곳에 둔다(2026-12-19 사용자 결정: 둘 다 둠, 프로젝트 설계). 이 절은 `trading/backtest/`(단계
S1의 매매 규칙 시뮬레이션: 예측 → 사전 정의 매매 규칙 → 비용·슬리피지 포함 가상 수익률)에 적용한다. 모형
연구용 평가인 `src/tchin/evaluation/backtest.py`(SPEC-§9-01 원문 모듈)는 `src/tchin/CLAUDE.md`를 따른다.

백테스트 방법론은 아래 "T-CHIN 원문 요구사항"의 ID + 원문 인용이 유일한 기준이다.

프로젝트 추가 규칙 (원문에 없는 운영 설계, 설계 문서 §7.3):
- 체결 시점 관례: 신호는 거래일 t 종가 기준으로 만들고, 체결은 다음 거래일 시가로 가정한다. 다른 관례를
  쓰면 백테스트 config에 명시한다.
- 한국 주식 매도 시 증권거래세를 비용에 넣는다.
- 수수료·세율·슬리피지 값은 코드에 하드코딩하지 않고 백테스트 config에 둔다.
- 승격 기준 수치는 시험 시작 전 사용자가 `config/promotion_criteria.yaml`에 고정한다. 시험 후 바꾸면 그
  시험은 무효다.
- 라이브러리: vectorbt를 1순위 후보로 두고, 구현 계획 단계에서 backtesting.py·자체 구현과 비교해 확정한다.
  위 규칙은 라이브러리와 무관하게 적용한다.

T-CHIN 원문 요구사항:

- **SPEC-§8.1-11**
> 거래 시뮬레이션은 체결 가능 시점·수수료·슬리피지·거래량과 turnover·시장 노출·MDD를 포함.
- **SPEC-§8.1-12**
> 포트폴리오 성과는 모델 예측 정확도와 별도로 평가.
- **SPEC-§8.1-13**
> 이는 모형 연구용 검증이며 투자 수익 보장 아님.
- **PAPER-§7.2-06**
> 거래비용·슬리피지·실제 체결 가능성·turnover를 반영한 경제 지표는 별도 검증한다.
- **PAPER-§7.2-08**
> 투자 수익을 보장하거나 실제 높은 R²를 전제하지 않는다.
- **PAPER-§7.2-04**
> 동일 날짜의 종목 간 의존성 및 장기 레이블의 중첩 때문에 IID bootstrap을 사용하지 않고 날짜 블록 재표집, HAC 및 민감도 분석을 적용한다.
- **SPEC-§8.1-04**
> 하이퍼파라미터·데이터 선택 후 P 잠금.

## 5. 테스트

- 테스트에서 실제 주문 API·증권사 API·DB를 절대 호출하지 않는다. 브로커·DB는 모킹한다.
- 3중 조건 각각이 거짓일 때 실주문이 막히는지, `risk_limits.yaml` 값이 `null`일 때 주문이 거부되는지,
  `config/KILL_SWITCH` 파일이 있으면 정지하는지를 테스트로 확인한다(임시 디렉터리 사용, 실제 `config/`
  파일을 만들거나 지우지 않는다).
- 작업 끝에 주문 경로·한도·킬스위치 변경은 `trading-safety-reviewer`, 백테스트 변경은 `backtest-validator`
  에이전트로 검토받는다.
