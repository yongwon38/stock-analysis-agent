# RA-TCHIN R1-sparse 내부 검증 전처리 재실험

- 수행자 **Codex (OpenAI)**
- 수행일 2026-12-25 (KST)
- 기준 커밋 `529a5d6`. 이번 실험의 코드 해시는 각 결과 폴더의 `manifest.json`에 기록한다.
- 데이터 스냅샷 `s0_v4`, 시드 `0` 하나. 증류 없이 실현 수익률 또는 기존 합성시험 타깃을 사용한다. 추가 비교 모델은 학습하지 않는다.

## 변경

이전 `R1-sparse`는 내부 검증에서 성숙한 과거 레이블만 사용했지만, 입력의 이상치 제한과 표준화는 바깥 학습 구간 전체에서 적합했다. 이제 각 내부 블록 첫 예측일 이전 피처로 전처리를 적합하고, 고정된 변환을 그 블록에 적용한다. 회귀 적합에는 블록 시작 전에 종료된 레이블을 쓴다. 선택한 상대 벌점으로 최종 재적합할 때는 해당 바깥 학습 구간 전체의 전처리를 사용한다.

2024-12-19부터 시작하는 잠금 구간 P 이전의 개발 구간을 사용한다. 실데이터는 기본 22그룹 설정의 17개 fold를 사용하며, 합성시험은 기존 33그룹 설정의 fold 0·4·8·12·16을 사용한다. 이전 결과는 각각 `experiments/ra_tchin_g22`와 `experiments/ra_tchin_synthetic`에 있다.

## 실행 명령

```powershell
.venv/Scripts/python.exe -B -m src.tchin.ra.run R1-sparse --config configs/ra_tchin_g22.yaml --out experiments/ra_tchin_codex_inner_preprocessing/real
.venv/Scripts/python.exe -B -m src.tchin.ra.run R1-sparse --synthetic --config configs/ra_tchin.yaml --out experiments/ra_tchin_codex_inner_preprocessing/synthetic
.venv/Scripts/python.exe -B -m src.tchin.ra.diagnose synthetic --out experiments/ra_tchin_codex_inner_preprocessing/synthetic
```

## 실데이터 결과

보정 후 MSE 비율은 각 예측 시계의 과거평균 대비 MSE 비율을 동일 가중치로 평균한 값이다. 낮을수록 좋다. 수정 전후의 평가 키(시계·fold·거래일), 실현 수익률, 과거평균이 같은지 확인했다. 평가 예측은 총 20,883건이다.

| 지표 | 수정 전 | 수정 후 |
|---|---:|---:|
| 보정 후 MSE 비율 | 0.996040 | 1.001701 |
| 보정 전 MSE 비율 | 0.995102 | 0.999997 |
| 과거평균을 이긴 개발 fold | 6/17 | 7/17 |
| 개발 구간 채택 기준 통과 | 아니오 | 아니오 |

수정 후 보정 예측의 MSE는 과거평균보다 약 0.17% 높았다. 20·60거래일의 표본외 R²는 개선됐고 120거래일은 +2.27%에서 −2.03%로 하락했다. [시계별 지표](real/metrics.csv) · [판정](real/decision.csv) · [실행 매니페스트](real/manifest.json)

## 합성시험 결과

3% 강도로 심은 네 신호의 보정 후 회수율 중앙값은 46.25%에서 34.56%로 하락했다. 두 실행 모두 기존 기준 50%에 미달했다. 수정 후 신호별 회수율은 최근 5일 수익률 78.21%, NVDA×환율 30.73%, 국면별 부호 21.92%, 비선형 시차 38.39%였다. 신호가 없는 타깃은 보정 후 과거평균으로 돌아갔다. [신호별 결과](synthetic/recovery.csv) · [판정](synthetic/judgement.csv) · [실행 매니페스트](synthetic/manifest.json)

## 코드 검증

관련 테스트 107개가 통과했다. 회귀 테스트는 내부 검증 기준일 이후의 피처를 바꾸고 기준일 이전 학습 행의 회귀 입력이 동일한지 확인한다.
