---
name: run-experiment
description: Use when running a new T-CHIN, baseline (P0) or configuration experiment (P0~P7) from config through training, out-of-sample evaluation, manifest and review.
---

# run-experiment

T-CHIN 실험(P0~P7) 실행 절차. `src/tchin/CLAUDE.md`를 함께 적용한다.

**방법론 기준:** 이 skill은 방법론을 요약하지 않는다. 실험 단계 정의, 분할, horizon, baseline, 평가 지표,
통계적 불확실성, 누수 규칙은 `docs/research/tchin_v2/REQUIREMENTS.md`의 아래 ID 항목(원문 인용)을 그대로
적용한다. 각 ID의 `출처 차이:`로 연결된 상대 문서 ID도 합집합으로 적용한다. 원문과 다르게 해야 하면
`docs/research/tchin_v2/DEVIATIONS.md`에 적고 사용자 승인 일자를 받기 전에는 원문대로 한다.

## 절차

- [ ] **단계 확인.** `config/stage.yaml`의 현재 단계를 읽는다. 실험은 S0 작업이다. 다른 단계에서 실험을
      요청받으면 먼저 사용자에게 확인한다. 단계 파일은 수정하지 않는다.
- [ ] **P단계 확인.** 이번 실험이 어느 P단계인지 정하고 그 정의를 REQUIREMENTS.md에서 그대로 읽는다.
  - 명세 실험 표: SPEC-§8.2-01 ~ SPEC-§8.2-08, 운영 조건 SPEC-§8.2-09, SPEC-§8.2-10, SPEC-§8.2-11
  - 논문 실험 표: PAPER-§7.1-07 ~ PAPER-§7.1-14
  - P0 baseline 목록은 SPEC-§8.2-01과 PAPER-§7.1-08의 합집합이다(REQUIREMENTS.md `출처 차이:` 참조).
  - 비교 설계 관련 항목: SPEC-§7-13, SPEC-§5-19, SPEC-§8.2-09, PAPER-§7.2-01
- [ ] **요구사항 ID 수집.** 구현·실험에 해당하는 ID를 REQUIREMENTS.md에서 모두 찾는다(영역 `data`/`model`/
      `train`/`xai`/`eval`/`serving`). 코드·config에 `# REQ: <ID>` 주석으로 남긴다.
- [ ] **config 작성.** 실험 config는 SPEC-§9-01 원문 위치·이름(`configs/{baseline,pure,lite,panel,hybrid}.yaml`)에
      둔다(2026-12-19 사용자 결정: 원문 배치를 따름). 대상 자산, horizon 집합, 분할 경계, seed, 데이터
      snapshot을 config에 명시하고 코드에 하드코딩하지 않는다.
  - **SPEC-§9-01** (권장 모듈 중 config)
> configs/{baseline,pure,lite,panel,hybrid}.yaml
  - horizon 집합: SPEC-§1-02, PAPER-§2.1-01, PAPER-§2.1-06 항목을 그대로 적용
  - 분할·purge: SPEC-§8.1-01, SPEC-§8.1-02, SPEC-§8.1-03, SPEC-§8.1-05, PAPER-§7.2-02, PAPER-§7.2-03 항목을 그대로 적용
  - 확증 구간(P) 잠금: 아래 원문대로 P 경계를 config에 고정하고, P를 하이퍼파라미터·피처·후보 선택에 쓰지 않는다.
    - **SPEC-§8.1-04**
> 하이퍼파라미터·데이터 선택 후 P 잠금.
    - **PAPER-§7.2-02**
> Expanding/rolling dev 창에서 후보를 선택한 뒤 확증 기간을 잠근다.
    - **SPEC-§4.1-06**
> 미래 확증 구간으로 후보 선택 금지.
    - 관련: PAPER-§5.1-06
  - 사전 고정해야 하는 값(비열등 마진·비용 목표·primary 비교 기준): SPEC-§5-20, SPEC-§9-08, SPEC-§8.1-10, PAPER-§7.2-07 항목을 그대로 적용. 수치를 임의로 정하지 않고 사용자에게 요청한다.
- [ ] **누수 테스트.** 학습 전에 누수·데이터 계약 테스트를 실행하고 통과를 확인한다.
  - 테스트 범위: SPEC-§9-05, PAPER-§8.2-05, SPEC-§9-01(테스트 파일 목록) 항목을 그대로 적용
  - point-in-time·한미 날짜·fold 내 적합: SPEC-§1.2-01 ~ SPEC-§1.2-08, PAPER-§2.2-01 ~ PAPER-§2.2-05 항목을 그대로 적용
  - 실행: `PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/test_leakage.py tests/integration/test_market_data_quality.py -q -p no:cacheprovider`
    (아직 없는 파일은 만들 대상이다. 없다는 이유로 이 단계를 건너뛰지 않는다. 생기기 전에는 있는 테스트만
    실행하고, 누수 테스트 부재는 통과가 아니라 공백(gap)으로 보고한다.)
- [ ] **학습.** 학습·후보 선택은 위 분할 항목(SPEC-§8.1-01, PAPER-§7.2-02)대로 하고, P는 잠근 채
      둔다(SPEC-§8.1-04, SPEC-§4.1-06). GPU 프로파일링·예산 관련 항목
      SPEC-§8.2-12, SPEC-§7-07, PAPER-§8.2-01, PAPER-§8.2-02, PAPER-§8.2-03을 그대로 적용한다.
- [ ] **OOS 평가.** horizon별 평가 지표와 절차는 REQUIREMENTS.md의 아래 항목을 그대로 적용한다(지표 목록을
      여기서 줄이거나 바꾸지 않는다. 명세와 논문 지표의 합집합이다).
  - 명세: SPEC-§8.1-09, SPEC-§8.1-10
  - 논문: PAPER-§7.2-05, PAPER-§7.2-07
  - 종속 표본·불확실성: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, PAPER-§7.2-04, SPEC-§8.2-11
  - 수용 판단: SPEC-§9-07, SPEC-§7-14, PAPER-§7.1-06, SPEC-§0-03
  - 실험 단계별 추가 평가(XAI·합성 DGP 등)는 해당 P단계 행과 SPEC-§8.3-01 ~ SPEC-§8.3-08,
    PAPER-§8.1-01 ~ PAPER-§8.1-12 항목을 그대로 적용. 예:
    - **PAPER-§8.1-12**
> 고정 모델 paired bootstrap과 시드/구조 재탐색 refit의 변동을 분리하고, 공통 Q_eval에서 상위 항의 Jaccard, 선택 빈도, 부호 안정성, lag peak 오차를 보고한다.
  - 모든 수치는 코드로 계산한다. 추정치를 결과처럼 쓰지 않는다(PAPER-§재현성-04).
- [ ] **manifest 저장.** 결과 manifest는 `experiments/<run_id>/`에 저장한다. 원문은 실험 결과·manifest의
      저장 위치를 정하지 않으므로 이 위치는 프로젝트 설계다(원문 변경 아님). 기록 항목은 SPEC-§9-06,
      PAPER-§재현성-03 항목을 그대로 적용한다. 모델 체크포인트·대용량 산출물은
      `experiments/<run_id>/artifacts/`(`.gitignore`의 `experiments/**/artifacts/`)에 두고 커밋하지 않는다.
- [ ] **experiment-reviewer 호출.** `experiment-reviewer` 에이전트에 config, manifest, 평가 결과를 넘겨
      검토받는다(통과/조건부/실패).
- [ ] **spec-fidelity-reviewer 호출.** `spec-fidelity-reviewer` 에이전트에 구현·config·평가 코드를 넘겨
      REQUIREMENTS.md 원문 충실도를 검사받는다. 원문과 다른 점은 `DEVIATIONS.md` + 사용자 승인 절차를 따른다.
- [ ] **결과 요약.** manifest의 코드 계산 수치만 인용해 요약한다. P단계, 모델 버전, 데이터 기준일,
      baseline 대비 결과, 두 에이전트 판정, 미해결 이슈를 적는다. baseline이 낫다면 그대로 보고한다.

## 완료 조건

- 실험 config가 `configs/`(SPEC-§9-01 원문 이름)에, 결과 manifest가 `experiments/<run_id>/`(프로젝트 설계)에
  있고, P 경계가 config에 고정되어 있다.
- 누수 테스트가 통과했다.
- REQUIREMENTS.md의 평가 항목(SPEC-§8.1-09, PAPER-§7.2-05 등) 중 빠진 것이 없거나, 빠진 것은
  `DEVIATIONS.md`에 사용자 승인과 함께 기록되어 있다.
- `experiment-reviewer`와 `spec-fidelity-reviewer` 판정이 결과 요약에 첨부되어 있다.
- 확증 구간(P)을 선택에 사용하지 않았다(SPEC-§8.1-04, PAPER-§7.2-02, SPEC-§4.1-06).

## 출처 차이 상대 항목 (합집합 적용, ID + 원문 그대로)

위에서 인용·언급한 ID의 `출처 차이:` 상대 ID 가운데 위에 없는 항목이다(상대의 상대 포함). 위 항목과
합집합으로 모두 적용한다.

- **SPEC-§0-14**
> 이는 기존 야구 실험 결과이며 T-CHIN 실측이 아니다.
- **SPEC-§2.1-08**
> L=60/120/250, lag basis q=4/8/16, R=4/8/16을 초기 탐색값으로 사용.
- **SPEC-§4.1-02**
> 탐색 구간의 사전 관측 OOF 의사잔차에서 후보 atom을 chunk 단위 생성 및 점수화. 훈련 데이터의 in-sample 잔차 방식도 대조군.
- **SPEC-§5-14**
> 실제 속도·VRAM 절감은 profiler로 측정.
- **SPEC-§6.4-05**
> 독립 지표/실제 결합분포 참조 및 공통 Q_eval에서 시드·fold 간 설명 비교.
- **SPEC-§6.4-06**
> 정확한 해석을 허용하지 않는 국면은 '불확실/표본 부족'으로 표시.
- **SPEC-§6.4-07**
> SHAP 비교는 동일 예측함수, 참조, 단위, perturbation budget으로 고정 모델에 한정.
- **SPEC-§7-16**
> 미래 외생변수의 실제 관측값을 예측 입력에 사용하지 않으며 장기 recursive rollout은 기본 방식으로 채택하지 않는다.
- **SPEC-§9-02**
> 초기 설정: L=120, p=20~40개 그룹, B=32~128, lag basis 8, rank 8, shallow TCN 대조군, AdamW, μ/s 분리, ν_h 학습 전역 스칼라, 2차 기본.
- **SPEC-§9-04**
> 조정 요구 없음: Full/Lite 모두 profiling.
- **SPEC-§9-09**
> 설명 완전성: 모든 항 + baseline/context = prediction (허용 오차), reference 일치; 미저장 잔여합 유지.
- **PAPER-§초록-17**
> 예측 성능
> 독립 미래 기간의 성능을 우선하며 단순 기준 모형의 승리도 허용
- **PAPER-§1.1-07**
> 표 1. CHIN-XAI 초안 [3] 표 1에 수록된 기존 야구 합성 실험 결과. T-CHIN 또는 신규 금융 결과가 아니다.
- **PAPER-§5.3-04**
> Full의 표현력 이득과 Lite 비열등성, 실제 end-to-end 학습 및 탐색 비용을 각각 측정한다.
- **PAPER-§6.1-07**
> 기본 항과 context의 차이를 모두 포함해야 완전성이 성립한다.
- **PAPER-§6.3-04**
> 설명 복원이 불안정하면 정확한 숫자 노출보다 집계·불확실 안내를 우선한다.
