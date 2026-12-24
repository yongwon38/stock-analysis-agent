# P0 batch 3 summary: panel_p1_n20_r2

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
| tchin_p1_n20 | native | 4220 | -0.0132268 | 2.13269e-06 | 6.94839e-06 | 0.000552705 | -2.6178 | -0.0243975 | -0.0428836 | -0.00823645 | 0.0123406 |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |
| tchin_p1_n20 | native | 4156 | -0.0957838 | 0.000252799 | 0.00306439 | 0.0359467 | -0.516118 | -0.202563 | -0.456175 | -0.0102889 | 0.0820848 |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |
| tchin_p1_n20 | native | 4096 | -0.126053 | 0.000357232 | 0.00778218 | 0.0582029 | -0.139219 | -0.238826 | -0.554705 | 0.0173566 | 0.109937 |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| tchin_p1_n20 | 4062 | 0.506401 | 0.508124 | -0.00172329 | -0.0209257 | 0.0179714 | 0.607558 | 0.401902 | 0.50473 | 0.602905 | 0.512046 | 0.49783 |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| tchin_p1_n20 | 4159 | 0.500361 | 0.520317 | -0.0199567 | -0.044007 | 0.00312575 | 0.707948 | 0.275188 | 0.491568 | 0.716038 | 0.514439 | 0.46486 |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| tchin_p1_n20 | 4178 | 0.454284 | 0.549545 | -0.0952609 | -0.142419 | -0.0495393 | 0.654181 | 0.210414 | 0.432298 | 0.715175 | 0.502677 | 0.332773 |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| tchin_p1_n20 | 4143 | 0.511224 | 0.59329 | -0.0820661 | -0.159317 | -0.0103608 | 0.726607 | 0.197033 | 0.46182 | 0.757664 | 0.568971 | 0.330677 |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| tchin_p1_n20 | 4084 | 0.55999 | 0.603085 | -0.043095 | -0.118756 | 0.0244858 | 0.857897 | 0.107341 | 0.482619 | 0.871694 | 0.593539 | 0.332061 |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |
| tchin_p1_n20 | 0.013649 | 0.0184369 | 0.00993178 | 0.514929 | 0.813744 | 0.923934 | 0.971564 | 0.0173117 | 0.157497 | 0.506401 | 0.00966572 | 158 | 4220 | -0.0132268 | 0.013649 | 0.0184369 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |
| tchin_p1_n20 | native | 4213 | -0.0228859 | 1.06574e-05 | 5.82299e-05 | 0.00620076 | -1.82461 | -0.0147532 | -0.0401701 | 0.00690952 | 0.272099 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |
| tchin_p1_n20 | 0.0301257 | 0.0391028 | 0.0216639 | 0.520769 | 0.831949 | 0.928792 | 0.972941 | 0.0178691 | 0.134044 | 0.500361 | -0.0186839 | 54 | 840 | -0.0220301 | 0.0308262 | 0.0413035 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |
| tchin_p1_n20 | native | 4198 | -0.076355 | 0.000212777 | 0.000604014 | 7.10561e-05 | -1.15521 | -0.00920572 | -0.0666263 | 0.0398046 | 0.728636 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |
| tchin_p1_n20 | 0.0596868 | 0.0748121 | 0.042195 | 0.483325 | 0.821343 | 0.925441 | 0.966651 | 0.028367 | 0.00228186 | 0.454284 | -0.149267 | 20 | 212 | -0.0450431 | 0.0604037 | 0.0797471 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |
| tchin_p1_n20 | 0.106121 | 0.132628 | 0.0759878 | 0.487007 | 0.804379 | 0.906641 | 0.938884 | 0.0418595 | 9.15198e-07 | 0.511224 | -0.0875379 | 13 | 70 | -0.0466645 | 0.10424 | 0.131352 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
| tchin_p1_n20 | 0.144598 | 0.18219 | 0.104819 | 0.494385 | 0.802734 | 0.893311 | 0.93042 | 0.0266564 | 0.00582179 | 0.55999 | -0.0508555 | 12 | 35 | -0.0752837 | 0.136392 | 0.177182 | 0 |
