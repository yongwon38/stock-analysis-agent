# T-CHIN 구현 대조표

원문 요구사항이 어디에 구현됐고 무엇이 남았는지 적는다. 원문은 `docs/research/tchin_v2/`, ID는 `REQUIREMENTS.md`.
"남음"은 생략이 아니라 순서다. 원문과 다르게 하려면 `DEVIATIONS.md`와 사용자 승인이 필요하다.

## 구현됨 (2026-12-23)

| 원문 | 내용 | 위치 | 검사 |
|---|---|---|---|
| SPEC-§2.1-01~04, 07, 08 | 값 기저 × 시차 기저, 경로 중심화, 1~5·5~20·20~120일 경계 | `model/temporal_basis.py` | `tests/test_basis.py`, `test_parity.py` |
| SPEC-§2.1-05, 06 | 변수별 TCN 비교군(변수 간 혼합 없음) | `model/encoder.py` | `test_ledger.py` |
| SPEC-§2.2-01, 02 | 저랭크 2차·3차 상호작용 | `model/interactions.py` | `test_parity.py` (수식 직접 계산과 일치) |
| SPEC-§2.3-01~05 | 국면 게이트: tanh, fold 참조 중심화, 해당 변수와 파생경로 제외, 별도 context 항 | `model/regime.py`, `configs/tchin_groups.yaml` | `test_ledger.py`, `test_basis.py` |
| SPEC-§2.3-04 | 단일 스칼라 게이트 대조군 | `interactions.py` `gate: scalar` | `test_ledger.py` |
| SPEC-§3.1-01~05 | 부분 풀링, 완전 공유·완전 독립 대조군, 공유/분리 투영 | `model/heads.py` | `test_ledger.py` |
| SPEC-§3.2-01~04, 07~12 | Student-t 위치·스케일, 마스크 NLL, Ω_H·Ω_2·Ω_3·Ω_L·Ω_G, 스케일 제한·점손실 대조군 | `model/heads.py`, `train/losses.py` | `test_parity.py` (scipy와 일치) |
| SPEC-§5-01, 02 | 일자별 기저 캐시, 윈도우 복제 없음 | `temporal_basis.py` | `test_parity.py` |
| PAPER-§8.2-05 | 기저·항별 합 완전성, 미분-차분 일치, cache parity | — | `tests/test_{basis,ledger,gradients,parity}.py` |

## 원문이 정하지 않아 정한 것

- 값 기저는 3차 B-spline 8개(SPEC-§5 예시의 d_b=8), 매듭은 학습 구간 분위수. 결측 표시와 경과일은 선형 1열.
- 변수 그룹 33개(SPEC-§9-02의 20~40). 2년·10년 금리와 스프레드는 스프레드가 앞의 둘로 계산되므로 한 그룹이다.
- 국면 변수 c는 SPEC-§1.1 표의 "시장"과 "거시" 행: KOSPI, KOSDAQ, SPY, QQQ, USD/KRW, DXY, VIX, 미국 금리.
- 파생경로 제외 목록은 `configs/tchin_groups.yaml` `related_context`.
- 학습 0단계는 학습 구간의 무조건부 Student-t다. 학습이 탐색 구간에서 도움이 안 되면 이 분포가 그대로 예측이 된다.
- 시계 가중치 w_h는 모두 1, τ는 1로 고정.

## P1~P3 실행 설정 (`configs/pure.yaml`, 결과를 보기 전에 고정)

- P0와 같은 17개 구간·행·레이블·입력·지표. seed 0 하나(DEVIATIONS SPEC-§8.2-11).
- 후보는 모형당 8개: L=120, q=8, R=8에서 시작해 L 60/250, q 4/16, R 4/16을 하나씩 바꾼 것과 강한 규제 1개.
- 구간·시계마다 탐색 구간 NLL로 고른다. P0의 L은 60 고정이었고 T-CHIN은 60/120/250 중에서 고른다.
- 학습률과 규제 범위는 구간 0의 탐색 구간(2007-10-05 이전)만 보고 정했다. 그보다 앞서 첫 시간 측정에서 구간 8과 16의
  탐색 손실이 화면에 나왔다. 확인된 것은 기본 학습률 1e-3이 과적합한다는 사실뿐이고, 구간 0에서도 같았다.

## 합성 자료 확인

심어 둔 "최근 5일 합 × 다른 변수" 관계를 시험 구간 R²로 측정했다. P1(가법)은 0 근처여야 정상이다.

| 학습 표본 | q=4 | q=8 | q=16 |
|---|---|---|---|
| 4,000 | 0.494 | 0.629 | 0.687 |
| 16,000 | 0.572 | 0.702 | 0.742 |
| 시차 기저의 이론 상한 | 0.652 | 0.759 | 0.800 |

SPEC-§8.3의 합성 DGP 실험이 아니라 구현 점검이다.

## 남음

| 단계 | 원문 | 할 일 |
|---|---|---|
| P2 | SPEC-§8.2-03 | "기존 CHIN+lag features" 비교군. CHIN v2 내부 초안이 저장소에 없어 원 구조를 확인해야 한다 |
| P2 | SPEC-§9-02 | shallow TCN 대조군 실행(코드는 있음, 단계당 약 5배 느림) |
| P1~P2 병행 | SPEC-§8.2-09, SPEC-§7 | 다종목(panel) 비교. 다른 한국 종목의 자료 수집이 먼저 필요하다 |
| P3 | SPEC-§8.2-04 | 스칼라 게이트 대조군 실행, 시차 모양 변화 확인 |
| P4 | SPEC-§8.2-05 | 공유/독립/부분 풀링, μ/s 분리, Student-t 대 MSE 실행. 순수 MSE 목적은 아직 코드가 없다 |
| P5 | SPEC-§4, §5 | 의사잔차 탐색(`train/discovery.py`), temporal racing(`train/racing.py`) |
| P5, P7 | SPEC-§8.3 | 합성 DGP(`evaluation/synthetic.py`) |
| P6 | SPEC-§7, §8.2-07 | Distilled, Hybrid, Lite/Full |
| P7 | SPEC-§6 | XAI(`xai/`): T-LFC, T-LIC, T-CFS, T-CSI, 지원 영역 검사 |
