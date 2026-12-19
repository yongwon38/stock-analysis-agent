---
name: promote-model
description: Use when reviewing whether to replace the production model or to raise the project stage (S0 to S4), producing a criteria comparison table and an approval request for the user.
---

# promote-model

모델 교체 또는 단계 상향 심사 절차.

**이 skill은 파일을 수정하지 않고 사용자에게 승인 요청만 한다.** `config/stage.yaml`,
`config/promotion_criteria.yaml`, `config/risk_limits.yaml`은 사용자만 수정하는 파일이다(hook으로 차단).
단계 상향·모델 교체의 실행은 사용자가 한다. 이 skill의 산출물은 대조표와 승인 요청문뿐이다.

**방법론 기준:** S0→S1(모델 채택) 판단의 T-CHIN 원문 요구사항은 `docs/research/tchin_v2/REQUIREMENTS.md`의
아래 ID 항목(원문 인용)을 그대로 적용한다. 이 skill은 그 내용을 요약하지 않는다. 인용된 ID에 `출처 차이:`
상대 ID가 있으면 그 상대 ID도 합집합으로 적용한다.

- **SPEC-§9-07**
> 성능 우위: 사전 정의 baseline 대비 독립 P에서 horizon별 개선 및 CI; 없으면 채택 보류.
- **SPEC-§7-14**
> 단순 baseline이 더 좋으면 baseline을 채택하는 것도 정당한 결과.
- **PAPER-§초록-17**
> 예측 성능
> 독립 미래 기간의 성능을 우선하며 단순 기준 모형의 승리도 허용
- **PAPER-§5.3-04**
> Full의 표현력 이득과 Lite 비열등성, 실제 end-to-end 학습 및 탐색 비용을 각각 측정한다.
- 그 밖에 적용: PAPER-§7.1-06, SPEC-§0-03, SPEC-§5-20, SPEC-§9-08, PAPER-§7.2-07, SPEC-§8.1-04,
  PAPER-§7.2-02, SPEC-§4.1-06

## 절차

- [ ] **심사 종류 확인.** 모델 교체인지, 어느 단계 전환(S0→S1, S1→S2, S2→S3, S3→S4)인지 정한다.
      `config/stage.yaml`의 현재 단계를 읽어 요청과 맞는지 확인한다.
- [ ] **기준 읽기.** `config/promotion_criteria.yaml`에서 해당 전환 블록(`S0_to_S1`, `S1_to_S2`, `S2_to_S3`,
      `S3_to_S4`)을 읽는다.
  - **기준 값 중 하나라도 `null`이면 심사는 통과할 수 없다.** 어떤 키가 `null`인지 보고하고 사용자에게
    입력을 요청한 뒤 심사를 멈춘다. 값을 추정하거나 대신 채우지 않는다.
  - 기준이 시험 시작 뒤에 바뀌었으면(파일 git 이력과 시험 시작일 비교) 그 시험은 무효로 보고한다.
- [ ] **증거 수집.** 기준에 대응하는 결과를 코드가 계산한 산출물에서만 가져온다.
  - S0→S1: 실험 config(`configs/`, SPEC-§9-01 원문 위치)로 실행한 결과 manifest(`experiments/<run_id>/`,
    프로젝트 설계)의 확증 구간(P) 결과. 평가 지표와 불확실성은 REQUIREMENTS.md의
    SPEC-§8.1-09, SPEC-§8.1-10, PAPER-§7.2-05, SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, PAPER-§7.2-04
    항목을 그대로 적용한 결과여야 한다. P가 선택에 쓰이지 않았는지 확인한다(SPEC-§8.1-04,
    PAPER-§7.2-02, SPEC-§4.1-06).
  - S1→S2: 백테스트 결과(`run-backtest` skill 산출물). 경제 지표 원문 SPEC-§8.1-11, SPEC-§8.1-12,
    PAPER-§7.2-06 참조.
  - S2→S3, S3→S4: 모의/실계좌 운영 기록(성과, 낙폭, 운영 사고, `daily-ops-check` 기록).
- [ ] **대조표 작성.** 기준 키마다 한 행: `기준 키 | 기준 값 | 실제 값 | 출처 파일 | 충족 여부`.
      실제 값은 산출물에서 그대로 옮긴다. 하나라도 미충족·`null`·증거 없음이면 전체 판정은 "통과 불가"다.
- [ ] **검토 agent 결과 첨부.**
  - 모델 교체·S0→S1: `experiment-reviewer`, `leakage-auditor`
  - S1→S2: `backtest-validator`
  - S2 이상(주문 경로 관련): `trading-safety-reviewer`
  - 모든 심사: `spec-fidelity-reviewer` 에이전트로 사용된 모델·실험·평가가 REQUIREMENTS.md 원문과
    `DEVIATIONS.md`(승인 일자 있는 항목만 유효)에 맞는지 검사받는다.
  - 각 판정(통과/조건부/실패)과 근거를 첨부한다. 실패·미해결 조건부가 있으면 통과 불가다.
- [ ] **사용자에게 승인 요청.** 대조표, agent 판정, 미해결 이슈, 권고(승인/보류)를 제시하고, 승인 시
      사용자가 직접 할 일(예: `config/stage.yaml` 수정, 모델 버전 교체)을 적는다. Claude는 어떤 보호 파일도
      수정하지 않는다. baseline 유지가 낫다는 결과도 그대로 권고한다.

## 완료 조건

- `config/promotion_criteria.yaml`의 해당 기준이 모두 채워져 있거나, `null` 키 목록과 입력 요청이 보고되어 있다.
- 기준 키별 대조표가 코드 계산 결과와 출처 파일로 작성되어 있다.
- 해당 검토 agent와 `spec-fidelity-reviewer` 판정이 첨부되어 있다.
- 사용자에게 승인 요청만 했고, `config/` 보호 파일과 모델 배포 상태는 바뀌지 않았다(`git status`로 확인).

## 출처 차이 상대 항목 (합집합 적용, ID + 원문 그대로)

위에서 인용·언급한 ID의 `출처 차이:` 상대 ID 가운데 위에 없는 항목이다(상대의 상대 포함). 위 항목과
합집합으로 모두 적용한다.

- **SPEC-§4.1-02**
> 탐색 구간의 사전 관측 OOF 의사잔차에서 후보 atom을 chunk 단위 생성 및 점수화. 훈련 데이터의 in-sample 잔차 방식도 대조군.
- **SPEC-§5-19**
> Full/T-Lite 동일 데이터·fold·seed·평가 지표 비교.
- **SPEC-§8.1-01**
> 시간순 expanding/rolling로 훈련 → 내부 탐색(D) → 확인(D) → 미사용 확증(P).
- **PAPER-§5.1-06**
> OOF 의사잔차를 구축하는 시간 블록과 후보 확인 블록을 분리하고 test를 선택에 사용하지 않는다.
