# P0 batch 1 summary: flow_enet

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
| elastic_net | residual_t | 4220 | 0.00165897 | -1.19456e-06 | 2.21648e-08 | 0.070837 | -2.5938 | -0.00040257 | -0.00192727 | 0.00106816 | 0.593628 |
| hist_mean | residual_t | 4220 | 0 | 0 | 0 | nan | -2.5934 | 0 | 0 | 0 | nan |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | residual_t | 4156 | -0.72716 | 0.00168696 | 0.0253005 | 0.0539814 | -0.0529063 | 0.260649 | -0.0783369 | 0.637089 | 0.155364 |
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | residual_t | 4096 | -0.921866 | 0.00170132 | 0.066578 | 0.122586 | 0.921085 | 0.821478 | 0.213323 | 1.60229 | 0.0199691 |
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 4062 | 0.516741 | 0.508124 | 0.00861645 | -0.000984737 | 0.0177253 | 0.916182 | 0.104104 | 0.510143 | 0.906204 | 0.513719 | 0.545932 |
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 4159 | 0.517432 | 0.520317 | -0.00288531 | -0.0175523 | 0.0108199 | 0.886322 | 0.117293 | 0.501807 | 0.884588 | 0.521337 | 0.4875 |
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 4178 | 0.549785 | 0.549545 | 0.000239349 | -0.0263344 | 0.0263284 | 0.905052 | 0.116366 | 0.510709 | 0.895404 | 0.555466 | 0.501144 |
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 4143 | 0.530533 | 0.59329 | -0.0627565 | -0.13372 | -0.0021663 | 0.797803 | 0.140653 | 0.469228 | 0.822834 | 0.575242 | 0.322888 |
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 4084 | 0.546278 | 0.603085 | -0.0568071 | -0.145452 | 0.0181195 | 0.81486 | 0.138186 | 0.476523 | 0.833497 | 0.5896 | 0.329412 |
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 0.0135175 | 0.018301 | 0.00992224 | 0.5109 | 0.786019 | 0.879147 | 0.930095 | 0.0173778 | 0.154477 | 0.516741 | 0.0347864 | 158 | 4220 | 0.00165897 | 0.0135175 | 0.018301 | 0 |
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | residual_t | 4213 | -0.0057734 | -1.2021e-05 | 3.00509e-05 | 0.452849 | -1.80787 | 0.00198232 | -0.00666539 | 0.011238 | 0.694863 |
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 0.0297998 | 0.0387744 | 0.0215885 | 0.494897 | 0.777356 | 0.870638 | 0.925944 | 0.0174953 | 0.149859 | 0.517432 | 0.00565205 | 54 | 840 | 0.00216678 | 0.0304158 | 0.0408117 | 0 |
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | residual_t | 4198 | 0.00456805 | -0.000355677 | 0.000300037 | 0.88644 | -1.15036 | -0.00435809 | -0.049481 | 0.0367517 | 0.840569 |
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 0.0569991 | 0.0719449 | 0.0406564 | 0.456646 | 0.761791 | 0.870414 | 0.919962 | 0.0596695 | 1.95678e-13 | 0.549785 | 0.0348206 | 20 | 212 | 0.0132605 | 0.0587286 | 0.0774906 | 0 |
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 0.12179 | 0.16651 | 0.0907784 | 0.381858 | 0.666747 | 0.76564 | 0.825072 | 0.114159 | 1.22605e-47 | 0.530533 | -0.07918 | 13 | 70 | -0.791229 | 0.124975 | 0.171834 | 0 |
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elastic_net | 0.174246 | 0.238016 | 0.135888 | 0.345703 | 0.559082 | 0.646973 | 0.71582 | 0.141874 | 2.12985e-72 | 0.546278 | -0.0616659 | 12 | 35 | -0.713825 | 0.164035 | 0.223688 | 0 |
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
