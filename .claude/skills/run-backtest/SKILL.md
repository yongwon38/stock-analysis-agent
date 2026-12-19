---
name: run-backtest
description: Use when simulating model forecasts as trading rules in a backtest with costs, slippage and execution assumptions to measure hypothetical returns.
---

# run-backtest

예측을 매매 규칙으로 바꿔 시뮬레이션하는 절차. `trading/CLAUDE.md`(특히 4절 백테스트 규칙)를 함께 적용한다.
이 skill은 `trading/backtest/`(단계 S1의 매매 규칙 시뮬레이션, 프로젝트 설계)를 다룬다. 모형 연구용 평가
`src/tchin/evaluation/backtest.py`(SPEC-§9-01 원문 모듈)는 이 skill이 아니라 `run-experiment` skill과
`src/tchin/CLAUDE.md`를 따른다(2026-12-19 사용자 결정: 둘 다 둠).
백테스트는 가상 시뮬레이션이며 주문을 내지 않는다. 브로커·주문 API를 호출하는 코드를 쓰지 않는다.

**방법론 기준:** 거래 시뮬레이션과 확증 구간 잠금에 관한 T-CHIN 원문 요구사항은
`docs/research/tchin_v2/REQUIREMENTS.md`의 아래 ID 항목(원문 인용)을 그대로 적용한다. 체결 관례·세금·
config 위치는 프로젝트 운영 규칙(`trading/CLAUDE.md` 4절)이다.

- **SPEC-§8.1-11**
> 거래 시뮬레이션은 체결 가능 시점·수수료·슬리피지·거래량과 turnover·시장 노출·MDD를 포함.
- **SPEC-§8.1-12**
> 포트폴리오 성과는 모델 예측 정확도와 별도로 평가.
- **PAPER-§7.2-06**
> 거래비용·슬리피지·실제 체결 가능성·turnover를 반영한 경제 지표는 별도 검증한다.
- 그 밖에 적용: SPEC-§8.1-13, PAPER-§7.2-08, PAPER-§7.2-04

## 절차

- [ ] **단계 확인.** `config/stage.yaml`을 읽는다. 백테스트는 S1 작업이다. 현재 단계(`config/stage.yaml`)가
      S1이 아니면 먼저 사용자에게 확인한다. 단계 파일은 수정하지 않는다.
- [ ] **모델·기간이 학습 구간과 겹치지 않는지 확인.** 사용할 예측의 모델 버전과 실험 manifest
      (`experiments/<run_id>/`, 프로젝트 설계)와 그 실험 config(`configs/`, SPEC-§9-01 원문 위치)를 찾아,
      백테스트 기간이 그 모델의 학습·후보 선택 구간과 겹치지 않는지 확인한다.
      확증 구간(P) 잠금 원문을 그대로 적용한다.
  - **SPEC-§8.1-04**
> 하이퍼파라미터·데이터 선택 후 P 잠금.
  - **PAPER-§7.2-02**
> Expanding/rolling dev 창에서 후보를 선택한 뒤 확증 기간을 잠근다.
  - **SPEC-§4.1-06**
> 미래 확증 구간으로 후보 선택 금지.
  - 매매 규칙·임계값·모델을 백테스트 결과로 고르는 것도 선택이다. 그 선택에 P 구간을 쓰지 않는다
    (루트 CLAUDE.md 절대 원칙 2, 위 원문 항목).
  - 레이블 만기·유니버스 관련: SPEC-§8.1-02, SPEC-§8.1-03, SPEC-§1.2-07, PAPER-§2.2-05 항목을 그대로 적용.
- [ ] **비용·슬리피지·체결 규칙 명시.** 백테스트 config에 다음을 적는다(코드에 하드코딩하지 않는다).
  - 체결 시점 관례(기본: 거래일 t 종가 신호 → 다음 거래일 시가 체결. 다르면 명시)
  - 수수료, 슬리피지, 한국 주식 매도 시 증권거래세
  - 거래량·체결 가능성 제약, 가격 척도(PAPER-§2.1-04, PAPER-§2.1-05)
  - 매매 규칙: 모델 출력(예측 분포·상승확률·분위수)에서 의견을 기계적으로 도출하는 사전 정의 규칙
  - 벤치마크(예: 매수 후 보유, 시장 지수)와 baseline 모델 예측을 쓴 같은 규칙의 대조 실행
- [ ] **승격 기준 고정 확인.** S1→S2 심사용이면 `config/promotion_criteria.yaml`의 `S1_to_S2` 값이 실행 전에
      사용자에 의해 채워져 있는지 확인한다. `null`이면 사용자에게 입력을 요청하고, 파일은 수정하지 않는다.
      시험 후 기준을 바꾸면 그 시험은 무효다.
- [ ] **실행.** 라이브러리는 `trading/CLAUDE.md` 4절에 따른다. config hash, 코드 버전, 모델 버전, 예측 시점,
      데이터 기준일을 결과와 함께 저장한다.
- [ ] **성과 산출 (코드로 계산).** 수익률(누적·연환산), MDD, Sharpe, turnover, 벤치마크 대비 초과성과,
      거래 횟수, 시장 노출을 비용 반영 전·후로 산출한다. 경제 지표의 원문 요구는 SPEC-§8.1-11,
      SPEC-§8.1-12, PAPER-§7.2-06을, 불확실성 평가는 PAPER-§7.2-04, SPEC-§8.1-07을 그대로 적용한다.
      LLM이 수치를 추정하지 않는다.
- [ ] **backtest-validator 호출.** `backtest-validator` 에이전트에 config, 결과, 사용 모델 manifest를 넘겨
      검토받는다(체결 가정, 비용 반영, 생존자 편향, 학습 구간 중복, 지나치게 좋은 결과의 원인).
- [ ] **결과 보고.** 비용·슬리피지 포함 여부와 기간을 명시하고, 원문대로 투자 수익 보장이 아님을 함께
      적는다(SPEC-§8.1-13, PAPER-§7.2-08).

## 완료 조건

- 백테스트 기간이 사용 모델의 학습·후보 선택 구간과 겹치지 않고, P 구간을 규칙 선택에 쓰지 않았다
  (SPEC-§8.1-04, PAPER-§7.2-02, SPEC-§4.1-06).
- 비용·슬리피지·세금·체결 규칙이 백테스트 config에 명시되어 있다.
- 수익률, MDD, Sharpe, turnover, 벤치마크 대비 성과가 코드로 계산되어 저장되어 있다.
- `backtest-validator` 판정이 결과에 첨부되어 있다.
