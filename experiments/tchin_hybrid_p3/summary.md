# P0 batch 3 summary: tchin_hybrid_p3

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
| garch_t | native | 4220 | 3.17195e-05 | -8.68115e-08 | 7.13195e-08 | 0.774819 | -2.64635 | -0.0529522 | -0.0713332 | -0.0369731 | 5.50261e-08 |
| hist_mean | residual_t | 4220 | 0 | 0 | 0 | nan | -2.5934 | 0 | 0 | 0 | nan |
| tchin_hybrid_p3 | native | 4220 | -0.0174535 | 2.10457e-06 | 9.73492e-06 | 0.00138539 | -2.63687 | -0.0434708 | -0.0628692 | -0.0266109 | 1.26268e-05 |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | native | 4156 | 0.00156281 | -0.000224473 | 0.000138134 | 0.791631 | -0.637905 | -0.324349 | -0.599589 | -0.111596 | 0.0107651 |
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |
| tchin_hybrid_p3 | native | 4156 | -0.125473 | 0.000249012 | 0.00404685 | 0.0368906 | -0.604556 | -0.291 | -0.567755 | -0.0713445 | 0.0252933 |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | native | 4096 | -0.00408378 | -0.000520262 | 0.000686197 | 0.701778 | -0.332073 | -0.431681 | -0.820975 | -0.124753 | 0.0146795 |
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |
| tchin_hybrid_p3 | native | 4096 | -0.140425 | 0.000212583 | 0.00899989 | 0.0736957 | -0.297732 | -0.39734 | -0.791999 | -0.0886797 | 0.0261366 |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| tchin_hybrid_p3 | 4062 | 0.507386 | 0.508124 | -0.000738552 | -0.01847 | 0.0174791 | 0.646318 | 0.363864 | 0.505091 | 0.64131 | 0.512092 | 0.49897 |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| tchin_hybrid_p3 | 4159 | 0.533301 | 0.520317 | 0.0129839 | -0.0110604 | 0.035351 | 0.737061 | 0.312281 | 0.524671 | 0.713393 | 0.53758 | 0.522651 |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| tchin_hybrid_p3 | 4178 | 0.527764 | 0.549545 | -0.0217808 | -0.0627094 | 0.0215414 | 0.695122 | 0.323592 | 0.509357 | 0.686692 | 0.556291 | 0.465241 |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| tchin_hybrid_p3 | 4143 | 0.564325 | 0.59329 | -0.0289645 | -0.0994509 | 0.0391564 | 0.770138 | 0.264095 | 0.517117 | 0.756215 | 0.604213 | 0.440594 |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| tchin_hybrid_p3 | 4084 | 0.54285 | 0.603085 | -0.0602351 | -0.131011 | 0.00661729 | 0.783597 | 0.177051 | 0.480324 | 0.799216 | 0.591299 | 0.35 |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 0.0135211 | 0.0183159 | 0.00980594 | 0.523934 | 0.80545 | 0.89763 | 0.954028 | 0.0230905 | 0.021873 | 0.508124 | 0 | 158 | 4220 | 3.17195e-05 | 0.0135211 | 0.0183159 | 0 |
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |
| tchin_hybrid_p3 | 0.0136356 | 0.0184753 | 0.00989272 | 0.521801 | 0.801896 | 0.898104 | 0.950948 | 0.0153469 | 0.270512 | 0.507386 | 0.010613 | 158 | 4220 | -0.0174535 | 0.0136356 | 0.0184753 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | native | 4213 | 0.000102499 | -1.57572e-06 | 1.34761e-06 | 0.842343 | -1.86509 | -0.0552382 | -0.0794866 | -0.0323074 | 7.07403e-05 |
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |
| tchin_hybrid_p3 | native | 4213 | -0.0198223 | 8.04442e-07 | 5.90087e-05 | 0.0835923 | -1.8512 | -0.0413419 | -0.066793 | -0.0157489 | 0.00625026 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 0.0297616 | 0.0386609 | 0.0212156 | 0.507477 | 0.809874 | 0.917161 | 0.960598 | 0.0110726 | 0.675637 | 0.520317 | 0 | 54 | 840 | 4.51962e-05 | 0.0303763 | 0.040855 | 0 |
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |
| tchin_hybrid_p3 | 0.0300468 | 0.0390442 | 0.0214639 | 0.511037 | 0.807263 | 0.91099 | 0.960836 | 0.0150288 | 0.294283 | 0.533301 | 0.0545152 | 54 | 840 | -0.0196544 | 0.0306186 | 0.0412555 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | native | 4198 | 0.000500602 | -2.33692e-05 | 1.77987e-05 | 0.800803 | -1.20287 | -0.0568617 | -0.119471 | -0.00732444 | 0.0484616 |
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |
| tchin_hybrid_p3 | native | 4198 | -0.0480315 | -1.17266e-05 | 0.000576184 | 0.0741065 | -1.17916 | -0.0331509 | -0.101901 | 0.023445 | 0.299318 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 0.0572816 | 0.0720917 | 0.0406077 | 0.509767 | 0.826822 | 0.93354 | 0.970939 | 0.0251792 | 0.00958932 | 0.549545 | 0 | 20 | 212 | 0.000290213 | 0.0588315 | 0.0779983 | 0 |
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |
| tchin_hybrid_p3 | 0.0588183 | 0.0738212 | 0.0416402 | 0.495474 | 0.820152 | 0.928061 | 0.96808 | 0.0219717 | 0.0342205 | 0.527764 | 0.0200736 | 20 | 212 | 0.0270158 | 0.0585406 | 0.0769486 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 0.101552 | 0.1266 | 0.0715506 | 0.50409 | 0.826756 | 0.934793 | 0.980991 | 0.0366287 | 2.79272e-05 | 0.59329 | 0 | 13 | 70 | 0.00135579 | 0.100053 | 0.128304 | 0 |
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |
| tchin_hybrid_p3 | 0.106492 | 0.134413 | 0.0749167 | 0.482916 | 0.821944 | 0.924447 | 0.967517 | 0.0522845 | 2.58379e-10 | 0.564325 | 0.039165 | 13 | 70 | -0.0860311 | 0.105411 | 0.133799 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| garch_t | 0.139722 | 0.17204 | 0.097325 | 0.513916 | 0.860352 | 0.958008 | 0.98999 | 0.0450133 | 1.19247e-07 | 0.603085 | 0 | 12 | 35 | -0.00102626 | 0.138681 | 0.170955 | 0 |
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
| tchin_hybrid_p3 | 0.144468 | 0.183349 | 0.102058 | 0.518799 | 0.827148 | 0.941406 | 0.990234 | 0.0368999 | 2.78552e-05 | 0.54285 | -0.0480622 | 12 | 35 | -0.0834985 | 0.141069 | 0.177858 | 0 |
