# P0 batch 3 summary: panel_p2_n20_r2

확인 구간(D) 성적만 포함, P 미사용

- Selection criterion: per fold, on that fold's own search segment only: residual_t models minimize search MSE of loc; native-distribution models (garch_t, arimax, tchin*) minimize search mean NLL of their native distribution; ties break to the earliest config in baseline.yaml order
- Block-length rule: circular moving-block bootstrap on date-ordered loss differentials vs hist_mean, block_len = max(5, h), n_boot 2000, seed 0; HAC (Newey-West) with h; sensitivity at block_len 5, 20, 60, 120
- dist_source `residual_t` = 잔차 보정 분포 (Student-t fit to the train-only fit's out-of-sample search residuals); `native` = the model's own distribution.
- R²_OOS and the NLL difference are relative to hist_mean on the same rows. Differentials are model loss minus hist_mean loss (negative = better than hist_mean).
- Every number below is formatted by code from metrics.csv (6 significant digits).

## Primary: R²_OOS and NLL vs hist_mean (h = 1, 60, 120)

### h=1

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4220 | 0 | 0 | 0 | nan | -2.5934 | 0 | 0 | 0 | nan |
| tchin_p2_n20 | native | 4220 | -0.0574934 | 1.19517e-05 | 2.78494e-05 | 8.27864e-05 | -2.6029 | -0.00950357 | -0.0278824 | 0.00730609 | 0.359745 |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |
| tchin_p2_n20 | native | 4156 | -0.0662114 | -0.000371257 | 0.00281977 | 0.179178 | -0.568595 | -0.25504 | -0.501295 | -0.0622331 | 0.0294994 |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |
| tchin_p2_n20 | native | 4096 | -0.197138 | -0.000124728 | 0.0131812 | 0.102084 | -0.2554 | -0.355008 | -0.670884 | -0.0951489 | 0.0178851 |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| tchin_p2_n20 | 4062 | 0.499261 | 0.508124 | -0.00886263 | -0.0278188 | 0.0125615 | 0.562016 | 0.434434 | 0.498225 | 0.563762 | 0.50655 | 0.489842 |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| tchin_p2_n20 | 4159 | 0.492667 | 0.520317 | -0.0276509 | -0.0615533 | 0.00336619 | 0.525416 | 0.457143 | 0.491279 | 0.533782 | 0.512162 | 0.470346 |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| tchin_p2_n20 | 4178 | 0.473432 | 0.549545 | -0.076113 | -0.129027 | -0.0251316 | 0.619338 | 0.29543 | 0.457384 | 0.657731 | 0.517467 | 0.388811 |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| tchin_p2_n20 | 4143 | 0.562877 | 0.59329 | -0.0304127 | -0.103802 | 0.0405564 | 0.766477 | 0.265875 | 0.516176 | 0.753319 | 0.603653 | 0.438356 |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| tchin_p2_n20 | 4084 | 0.567581 | 0.603085 | -0.0355044 | -0.131256 | 0.0536484 | 0.786033 | 0.235657 | 0.510845 | 0.777424 | 0.609764 | 0.420242 |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |
| tchin_p2_n20 | 0.0139083 | 0.0188354 | 0.0101164 | 0.500474 | 0.808294 | 0.916825 | 0.967773 | 0.0130654 | 0.463347 | 0.499261 | -0.00357881 | 158 | 4220 | -0.0574934 | 0.0139083 | 0.0188354 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |
| tchin_p2_n20 | native | 4213 | -0.0399493 | 2.61929e-05 | 9.31892e-05 | 0.00131617 | -1.82693 | -0.017072 | -0.042596 | 0.00646746 | 0.233399 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |
| tchin_p2_n20 | 0.0302514 | 0.0394276 | 0.0217527 | 0.517921 | 0.830287 | 0.93259 | 0.973653 | 0.0332566 | 0.000175122 | 0.492667 | -0.0174668 | 54 | 840 | -0.0379857 | 0.0308809 | 0.0416247 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |
| tchin_p2_n20 | native | 4198 | -0.0741355 | 0.000126423 | 0.000660863 | 0.00592386 | -1.15165 | -0.00563991 | -0.0674671 | 0.0484408 | 0.845429 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |
| tchin_p2_n20 | 0.0595143 | 0.0747349 | 0.0422243 | 0.462601 | 0.790376 | 0.905669 | 0.960219 | 0.0408701 | 1.57234e-06 | 0.473432 | -0.0893758 | 20 | 212 | -0.0522369 | 0.0604424 | 0.0800211 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |
| tchin_p2_n20 | 0.103117 | 0.130826 | 0.0743176 | 0.467276 | 0.770212 | 0.887632 | 0.940327 | 0.0467723 | 2.43757e-08 | 0.562877 | 0.0368657 | 13 | 70 | -0.072562 | 0.101321 | 0.132967 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
| tchin_p2_n20 | 0.145106 | 0.187853 | 0.104381 | 0.513916 | 0.804199 | 0.906494 | 0.943359 | 0.0568639 | 5.92803e-12 | 0.567581 | 0.0255115 | 12 | 35 | -0.121416 | 0.139628 | 0.180943 | 0 |
