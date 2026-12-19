# 2026-07-02 업무일지

## 1. Supabase 데이터 적재 상태 확인

Supabase DB에 실제 데이터가 잘 적재되어 있는지 읽기 전용으로 확인했다.

확인한 주요 테이블:

| 테이블 | 상태 |
|---|---:|
| `asset_master` | 26개 자산 |
| `raw_market_data` | 604,948행 |
| `market_data_daily_wide` | 5,343행 확인 후 최신화로 5,347행 |
| `market_data_column_map` | 105개 컬럼 |
| `market_data_ingestion_runs` | 적재 실행 이력 확인 |
| `engineered_features` | 0행 |
| `model_labels` | 0행 |
| `model_predictions` | 0행 |

초기 확인 결과:

```text
raw_market_data 기간: 2006-01-02 ~ 2026-01-09
market_data_daily_wide 기간: 2006-01-02 ~ 2026-06-28
```

Supabase 연결은 `.env`의 `SUPABASE_DB_URL`을 사용했다. 샌드박스 네트워크 제한 때문에 DB 접속 명령은 권한 허용 후 실행했다.

## 2. 최신 wide market data 적재

Supabase `market_data_daily_wide`를 최신화하기 위해 daily wide market data batch를 실행했다.

실행 범위:

```text
2026-06-26 ~ 2026-07-03
```

실행 결과:

```text
partial_success
stored=299
missing=89
```

성공한 scope:

```text
yfinance kr_stocks: 90 points
yfinance us_stocks: 120 points
yfinance indexes: 34 points
yfinance fx: 21 points
yfinance commodities: 25 points
yfinance rates: 4 points
yfinance risk: 5 points
```

실패한 scope:

```text
pykrx kr_stocks: failed
points=0
missing=50
```

최신화 후 확인 결과:

```text
market_data_daily_wide rows: 5,347
기간: 2006-01-02 ~ 2026-07-02
```

`2026-07-03`까지 실행했지만, 실제 데이터 제공사가 반환한 최신 거래 데이터는 `2026-07-02`까지였다.

## 3. GitHub Actions 매일 배치 설정 확인

Supabase 테이블에도 매일 배치가 돌도록 설정되어 있는지 확인했다.

확인한 파일:

```text
.github/workflows/daily-wide-market-data.yml
```

확인 내용:

```text
cron: 30 9 * * *
KST 기준: 매일 18:30
env: SUPABASE_DB_URL: ${{ secrets.SUPABASE_DB_URL }}
command: pipeline run-daily-wide-market-data
```

즉, GitHub repo secret `SUPABASE_DB_URL`이 등록되어 있고 workflow 파일이 push되어 있으면 매일 Supabase 대상으로 wide market data 적재가 가능하다.

주의점:

```text
gh CLI는 로컬 환경에 설치되어 있지 않아 GitHub secret 등록 여부는 직접 확인하지 못했다.
workflow 파일은 로컬 git 기준 untracked 상태였다.
```

## 4. pykrx 실패 원인 분석

`pykrx kr_stocks` 실패 원인을 분석했다.

확인 결과:

```text
pykrx.get_market_ohlcv_by_date()
-> 삼성전자 OHLCV는 정상 반환

pykrx.get_market_trading_value_by_date()
pykrx.get_market_trading_volume_by_date()
-> 여러 날짜 구간에서 (0, 0) 빈 DataFrame 반환
```

Supabase의 pykrx 수급 컬럼 30개도 모두 non-null count가 0이었다.

결론:

```text
적재 주기 문제가 아니라 pykrx 투자자 수급 API 사용 방식/엔드포인트/데이터 소스 문제에 가깝다.
```

추가로 발견한 코드상 문제:

```text
pykrx 실행 시 yfinance 담당 컬럼도 unsupported missing으로 집계됨
pykrx 한글 컬럼명 매핑 문자열이 깨져 있음
수급 데이터가 들어와도 컬럼 매칭 실패 가능성이 있음
```

개선 방향:

```text
daily batch에서 pykrx 실패를 전체 실패로 보지 않도록 분리
pykrx 수급 API 복구 또는 대체 데이터 소스 검토
외국인/기관/연기금 수급 컬럼 적재 재설계
```

## 5. wide 테이블 최근 데이터 조회

`market_data_daily_wide`의 최신 3개 `trade_date`에 대해 전체 105개 컬럼 값을 확인했다.

조회 날짜:

```text
2026-07-02
2026-07-01
2026-06-30
```

요약:

```text
2026-07-02: non-null 52개, null 53개
2026-07-01: non-null 61개, null 44개
2026-06-30: non-null 61개, null 44개
```

주요 특징:

```text
pykrx 수급 컬럼은 모두 NULL
2026-07-02 한국 주식 close 일부 NULL
미국 주식, 글로벌 지수, 환율, 원자재 일부는 정상 적재
```

## 6. AGBM-t 삼성전자 예측 실험 구현

`ML_models/AGBM_finance_paper_draft_KR.pdf`와 `ML_models/예시_AGBM_t_finance_experiment.ipynb`를 참고해 삼성전자 예측 실험을 구현했다.

생성한 주요 파일:

```text
ML_models/v1_260702/agbm_samsung_experiment.py
ML_models/v1_260702/agbm_samsung_experiment.ipynb
ML_models/v1_260702/agbm_samsung_report.md
ML_models/v1_260702/agbm_samsung_outputs/
```

실험 설정:

```text
데이터 소스: Supabase market_data_daily_wide
예측 대상: kr_005930_close
타깃: 다음 1거래일 로그수익률
window: 60일
horizon: 1
split: train 70%, valid 15%, test 15%
모델: Attention-guided Bayesian projection + GRU fallback + Student-t likelihood
```

환경 제약:

```text
Windows CPU 환경이라 mamba-ssm은 사용하지 않음
GRU fallback 사용
PyTorch CPU 설치: torch==2.12.1+cpu
```

결측 처리:

```text
원본 데이터 컬럼: 105개
결측률 50% 이하 유지 컬럼: 64개
결측률 50% 초과 제외 컬럼: 41개
변환 후 학습 feature: 86개
```

학습 결과:

```text
epochs: 8
test samples: 792
```

주요 test 성능:

| 지표 | 값 |
|---|---:|
| MSE | 0.00067365 |
| MAE | 0.01706384 |
| Directional accuracy | 43.56% |
| Test NLL | -2.3555 |
| Coverage 80% | 82.20% |
| Coverage 90% | 90.28% |
| Coverage 95% | 94.32% |
| VaR 1% breach | 1.39% |
| VaR 5% breach | 3.91% |
| Mean Student-t df | 4.68 |

해석:

```text
point forecast는 약함
분포 예측과 coverage는 상대적으로 양호
```

## 7. R² 및 직관적 성능 해석

모델 결과를 R² 관점에서 추가 해석했다.

전체 test 기준:

```text
R²: -0.0113
상관계수 y_true vs mu: -0.0837
RMSE: 0.02595
MAE: 0.01706
방향 예측 정확도: 43.56%
```

해석:

```text
수익률 평균 예측은 단순 평균 예측보다도 약간 나쁨
평균 수익률/방향 예측 모델로는 좋지 않음
NLL과 coverage 기준으로는 분포 예측 쪽 가능성이 있음
```

## 8. 2026년 6월 rolling one-step 종가 비교

사용자가 실제 판단은 종가 기준으로 한다고 하여, 2026년 6월 한 달에 대해 rolling one-step 예측과 실제 종가를 비교했다.

생성한 파일:

```text
ML_models/v1_260702/agbm_samsung_june_2026_comparison.py
ML_models/v1_260702/agbm_samsung_outputs/june_2026_rolling_predictions.csv
ML_models/v1_260702/agbm_samsung_outputs/june_2026_comparison_report.md
ML_models/v1_260702/agbm_samsung_outputs/june_2026_actual_vs_predicted_price.png
ML_models/v1_260702/agbm_samsung_outputs/june_2026_metrics.json
```

평가 방식:

```text
각 행은 직전 60일 window로 다음 1거래일을 예측
예측 로그수익률 mu를 종가로 변환
predicted_close = previous_close * exp(mu)
```

종가 기준 성능:

| 지표 | 값 |
|---|---:|
| 평가 row | 21개 |
| 종가 R² | -0.0817 |
| 종가 RMSE | 20,831원 |
| 종가 MAE | 17,552원 |
| 종가 MAPE | 5.34% |

종가 방향 성능:

| 지표 | 값 |
|---|---:|
| 상승 recall | 45.45% |
| 하락 recall | 60.00% |
| 상승 precision | 55.56% |
| 하락 precision | 50.00% |
| 참고용 accuracy | 52.38% |

제외/주의 날짜:

```text
2026-06-03
2026-06-28
```

해석:

```text
종가 기준 R²가 음수이므로 설명력은 부족
상승 포착은 약하고 하락 포착이 조금 더 나음
precision도 강하지 않아 방향성 신호로 쓰기 어려움
```

## 9. 성능 부진 원인 분석 보고서 작성

모델이 전일 종가에서 거의 변하지 않는 예측을 한다는 문제를 분석해 개선 보고서를 작성했다.

생성한 파일:

```text
ML_models/report_for_better_260702.md
```

핵심 진단:

```text
예측 평균 수익률 mu가 0 근처로 과도하게 수축
predicted_close ≈ previous_close 현상 발생
모델이 평균 예측보다 scale/df로 불확실성을 설명하는 방식으로 학습됨
```

2026년 6월 변동폭 비교:

| 항목 | 실제 | 예측 | 예측/실제 |
|---|---:|---:|---:|
| 로그수익률 표준편차 | 0.06484 | 0.00345 | 5.3% |
| 절대 로그수익률 평균 | 0.05331 | 0.00147 | 2.8% |
| 종가 이동 평균절대값 | 17,571원 | 463원 | 2.6% |
| 종가 이동 표준편차 | 21,198원 | 1,044원 | 4.9% |

개선 방향:

```text
horizon=5/20 누적수익률 실험
NLL + Huber(mu, y) + direction BCE 보조손실
예측 변동폭 collapse metric 추가
모멘텀, 상대수익률, lead-lag, 수급 feature 강화
baseline 모델과 AGBM ablation 비교
pykrx 수급 데이터 복구
```

## 10. 오늘 생성/수정한 주요 산출물

주요 신규 산출물:

```text
ML_models/v1_260702/agbm_samsung_experiment.py
ML_models/v1_260702/agbm_samsung_experiment.ipynb
ML_models/v1_260702/agbm_samsung_report.md
ML_models/v1_260702/agbm_samsung_outputs/
ML_models/v1_260702/agbm_samsung_june_2026_comparison.py
ML_models/report_for_better_260702.md
what_i_did_260702.md
```

주요 출력 파일:

```text
training_history.csv
predictions_test.csv
metrics.json
baseline_metrics.json
experiment_metadata.json
training_curve.png
test_prediction_tail.png
attention_interaction_heatmap.png
june_2026_rolling_predictions.csv
june_2026_comparison_report.md
june_2026_actual_vs_predicted_price.png
june_2026_metrics.json
```

## 11. 남은 과제

다음 작업 우선순위:

1. `horizon=5`, `horizon=20` 누적수익률 타깃으로 재실험
2. 종가 기준 R², recall, precision, 예측 변동폭 ratio를 자동 평가 metric으로 고정
3. `NLL + Huber(mu, y)` 또는 `NLL + direction BCE` 보조손실 실험
4. 삼성전자 모멘텀/상대수익률/lead-lag feature 추가
5. pykrx 수급 데이터 복구 또는 대체 데이터 소스 검토
6. Ridge, tree model, deterministic GRU baseline과 비교
7. GitHub Actions workflow와 `SUPABASE_DB_URL` secret 실제 등록 여부 확인

## 12. 전체 결론

오늘 작업으로 Supabase 적재 상태 확인부터 최신화, 배치 설정 점검, AGBM-t 실험 구현, 6월 rolling 종가 비교, 성능 부진 원인 분석까지 end-to-end로 진행했다.

현재 모델은 분포 예측 관점에서는 일부 가능성이 있지만, 실제 종가 판단용 point forecast로는 부족하다. 가장 큰 문제는 예측 수익률 `mu`가 거의 0으로 수축해 예측 종가가 전일 종가와 거의 같아지는 것이다.

따라서 다음 단계는 모델 구조를 무작정 키우는 것이 아니라, 먼저 **타깃 horizon, loss function, feature engineering, 종가 기준 평가 체계**를 개선하는 쪽이 맞다.
