# 삼성전자 AGBM-t 예측 실험 보고서

## 요약
- 데이터 소스: Supabase `market_data_daily_wide`
- 원본 기간: 2006-01-02 ~ 2026-07-02
- 예측 대상: 삼성전자 다음 1거래일 로그수익률 (`kr_005930_close`)
- 원본 데이터 컬럼: 105개
- 결측률 50% 이하로 유지한 원본 컬럼: 64개
- 결측률 50% 초과로 제외한 원본 컬럼: 41개
- 변환 후 학습 feature: 86개
- window: 60일, horizon: 1거래일
- split: train 3702, valid 792, test 792

## 모델
- 논문 초안의 AGBM-t 구조를 축소 구현했다.
- Attention-guided Bayesian projection으로 feature-level uncertainty를 구성했다.
- Windows CPU 환경 제약 때문에 Mamba block은 GRU sequence mixer fallback으로 대체했다.
- 출력 head는 Student-t likelihood의 `mu`, `scale`, `df`를 예측한다.

## 성능 지표
| metric | AGBM-t | baseline |
|---|---:|---:|
| MSE | 0.00067365 | 0.00066834 |
| MAE | 0.01706384 | 0.01695481 |
| Directional accuracy | 0.4356 | 0.4583 |
| NLL | -2.355526 | -2.082829 gaussian |

| calibration metric | value | target/reference |
|---|---:|---:|
| Coverage 50% | 0.5795 | 0.50 |
| Coverage 80% | 0.8220 | 0.80 |
| Coverage 90% | 0.9028 | 0.90 |
| Coverage 95% | 0.9432 | 0.95 |
| VaR 1% breach | 0.0139 | 0.01 |
| VaR 5% breach | 0.0391 | 0.05 |
| PIT mean | 0.5073 | 0.50 |
| PIT std | 0.2708 | 약 0.2887 |
| Mean Student-t df | 4.6828 | 낮을수록 fat-tail |

## 산출물
- `ML_models/v1_260702/agbm_samsung_experiment.ipynb`
- `ML_models/v1_260702/agbm_samsung_outputs/training_history.csv`
- `ML_models/v1_260702/agbm_samsung_outputs/predictions_test.csv`
- `ML_models/v1_260702/agbm_samsung_outputs/metrics.json`
- `ML_models/v1_260702/agbm_samsung_outputs/training_curve.png`
- `ML_models/v1_260702/agbm_samsung_outputs/test_prediction_tail.png`
- `ML_models/v1_260702/agbm_samsung_outputs/attention_interaction_heatmap.png`

## 한계
- 단일 종목 일봉 기반 실험이므로 논문에서 권장한 다중자산 대규모 패널 실험보다 표본 다양성이 작다.
- pykrx 수급 컬럼은 결측률 50% 초과로 제외되었다.
- 거래비용, 슬리피지, 포지션 제약을 반영한 투자전략 백테스트는 포함하지 않았다.
