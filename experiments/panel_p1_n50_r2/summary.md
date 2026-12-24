# P0 batch 3 summary: panel_p1_n50_r2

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
| tchin_p1_n50 | native | 4220 | -0.00686334 | 3.64545e-07 | 4.3358e-06 | 0.0289253 | -2.6173 | -0.0239042 | -0.0415476 | -0.0081868 | 0.0129882 |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |
| tchin_p1_n50 | native | 4156 | -0.115803 | 6.34552e-05 | 0.004318 | 0.0872828 | -0.377331 | -0.0637758 | -0.337686 | 0.184187 | 0.643588 |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |
| tchin_p1_n50 | native | 4096 | -0.130566 | -0.000869054 | 0.0100799 | 0.186587 | 0.142195 | 0.0425874 | -0.537913 | 0.781749 | 0.90116 |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| tchin_p1_n50 | 4062 | 0.507386 | 0.508124 | -0.000738552 | -0.0162482 | 0.0162543 | 0.684109 | 0.324825 | 0.504467 | 0.679714 | 0.511409 | 0.498847 |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| tchin_p1_n50 | 4159 | 0.517673 | 0.520317 | -0.00264487 | -0.0257333 | 0.019007 | 0.762477 | 0.25213 | 0.507304 | 0.75547 | 0.525143 | 0.494592 |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| tchin_p1_n50 | 4178 | 0.515079 | 0.549545 | -0.0344663 | -0.076837 | 0.00957396 | 0.746516 | 0.232731 | 0.489623 | 0.755864 | 0.542749 | 0.429412 |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| tchin_p1_n50 | 4143 | 0.570601 | 0.59329 | -0.0226889 | -0.08521 | 0.0309015 | 0.862897 | 0.144214 | 0.503555 | 0.860005 | 0.595285 | 0.418966 |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| tchin_p1_n50 | 4084 | 0.564887 | 0.603085 | -0.0381978 | -0.11998 | 0.0235064 | 0.903776 | 0.0499692 | 0.476873 | 0.922135 | 0.591078 | 0.254717 |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |
| tchin_p1_n50 | 0.0135987 | 0.0183789 | 0.0099132 | 0.516825 | 0.816588 | 0.921801 | 0.971801 | 0.0175098 | 0.148581 | 0.507386 | 0.00957183 | 158 | 4220 | -0.00686334 | 0.0135987 | 0.0183789 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |
| tchin_p1_n50 | native | 4213 | -0.00855088 | -5.47314e-06 | 3.06275e-05 | 0.17505 | -1.83239 | -0.0225326 | -0.0465833 | -0.000883888 | 0.0901409 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |
| tchin_p1_n50 | 0.029914 | 0.0388279 | 0.0215049 | 0.513411 | 0.82198 | 0.920484 | 0.971991 | 0.0150311 | 0.294107 | 0.517673 | 0.0169787 | 54 | 840 | -0.00814147 | 0.0307145 | 0.0410219 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |
| tchin_p1_n50 | native | 4198 | -0.0659055 | 0.000111793 | 0.000609968 | 0.0056073 | -1.17861 | -0.0325984 | -0.0882908 | 0.0143449 | 0.211443 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |
| tchin_p1_n50 | 0.0587247 | 0.074448 | 0.0415886 | 0.494283 | 0.834921 | 0.937113 | 0.971891 | 0.0218716 | 0.0355073 | 0.515079 | -0.0240367 | 20 | 212 | -0.0645884 | 0.0598491 | 0.0804894 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |
| tchin_p1_n50 | 0.106392 | 0.133834 | 0.0768012 | 0.489654 | 0.818576 | 0.904716 | 0.934071 | 0.0234121 | 0.0206753 | 0.570601 | 0.010066 | 13 | 70 | -0.120144 | 0.105057 | 0.135885 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
| tchin_p1_n50 | 0.145239 | 0.182555 | 0.10508 | 0.493164 | 0.791992 | 0.885254 | 0.924316 | 0.0369409 | 2.71726e-05 | 0.564887 | -0.0844556 | 12 | 35 | -0.0948471 | 0.140862 | 0.178787 | 0 |
