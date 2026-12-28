# GL-CHIN 구조 진단 (2026-12-28)

보고서: `docs/research/s0/gl_chin_architecture_diagnosis.md`. 규칙: `rules.yaml`. 모델 설정: `configs/gl_chin_derived.yaml`(바꾸지 않음).
시드 0. 가짜 신호 난수 `default_rng([난수 번호, 2028])`, 번호 42·43·44. 자료는 2024-12-18까지만 읽는다.

저장소 맨 위 폴더에서 `PYTHONPATH=.`로 실행한다.

```
python -m experiments.gl_chin_diagnosis.diagnose --real --planted   # 약 60분, GPU
python -m experiments.gl_chin_diagnosis.diagnose --other            # R0와 40개 입력, LightGBM, 인코더 내부, 첫 인코더
python -m experiments.gl_chin_diagnosis.analyse                     # 표 (학습 없음, 약 4분)
python -m experiments.gl_chin_diagnosis.planted_table
python -m experiments.gl_chin_diagnosis.followup                    # 결과를 본 뒤 더한 비교
python -m experiments.gl_chin_diagnosis.check_scores                # 저장된 예측·점수와 대조
python -m experiments.gl_chin_diagnosis.figures
```

예측과 계수(`artifacts/`)는 git에 올리지 않는다. 표의 오차 감소와 R²는 비율이다(0.01 = 1%).

| 파일 | 내용 |
|---|---|
| comparisons, by_window, without_window_0, by_stock, left_out | 모델 비교, 구간별, 종목별, 학습에서 뺀 종목 |
| error_parts, common_and_own, pieces, terms, terms_windows | 오차 분해, 시장·종목 부분, 성분과 항별 기여 |
| penalty_choice, penalty_choice_windows, penalty_fixed, choices, followup_choice | 벌점 선택 |
| loss_weights, column_drift | 손실 가중치, 학습과 시험의 입력 차이 |
| encoder_latent, encoder_lag_weights, first_encoder | 인코더 |
| followup_columns, lgbm | R0의 입력별 비교, LightGBM |
| planted_summary, planted_windows, planted_pairs, planted_pairs_summary | 가짜 신호 |
| check_forecasts, check_scores | 재현 확인 |
