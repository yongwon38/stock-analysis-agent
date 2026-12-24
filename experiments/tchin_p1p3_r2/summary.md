# P0 batch 3 summary: tchin_p1p3_r2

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
| tchin_p1 | native | 4220 | -0.0106953 | 9.07861e-07 | 6.68738e-06 | 0.0102709 | -2.6198 | -0.0263963 | -0.0431409 | -0.0118507 | 0.00270247 |
| tchin_p2 | native | 4220 | -0.0140382 | 1.81302e-06 | 7.9045e-06 | 0.00171493 | -2.60625 | -0.0128547 | -0.0289837 | 0.00217488 | 0.124007 |
| tchin_p3 | native | 4220 | -0.0173046 | 2.90952e-06 | 8.85991e-06 | 5.23082e-05 | -2.60812 | -0.0147169 | -0.0320397 | 0.00161249 | 0.122605 |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4156 | -0.0833095 | -0.000765366 | 0.00368294 | 0.23394 | -0.558919 | -0.245364 | -0.500022 | -0.0398685 | 0.0430161 |
| tchin_p2 | native | 4156 | -0.244075 | -2.14707e-05 | 0.00936875 | 0.100143 | -0.139123 | 0.174432 | -0.143179 | 0.497537 | 0.283195 |
| tchin_p3 | native | 4156 | -0.104531 | 5.93025e-05 | 0.00383801 | 0.0825751 | -0.195603 | 0.117953 | -0.182924 | 0.467997 | 0.475567 |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4096 | -0.036216 | -0.00317336 | 0.00498868 | 0.616414 | -0.281217 | -0.380824 | -0.775823 | -0.0645913 | 0.0355316 |
| tchin_p2 | native | 4096 | 0.0824408 | -0.00707524 | 0.00198264 | 0.31775 | 0.168547 | 0.068939 | -0.336565 | 0.470917 | 0.732557 |
| tchin_p3 | native | 4096 | -0.0858072 | -0.00197263 | 0.0071345 | 0.28278 | -0.0156544 | -0.115262 | -0.516178 | 0.23887 | 0.543955 |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| tchin_p1 | 4062 | 0.498769 | 0.508124 | -0.009355 | -0.0300345 | 0.0115707 | 0.507267 | 0.48999 | 0.498629 | 0.508616 | 0.506776 | 0.490481 |
| tchin_p2 | 4062 | 0.506401 | 0.508124 | -0.00172329 | -0.0224089 | 0.0211841 | 0.486919 | 0.526527 | 0.506723 | 0.480305 | 0.51512 | 0.498342 |
| tchin_p3 | 4062 | 0.506647 | 0.508124 | -0.0014771 | -0.0199409 | 0.016002 | 0.602713 | 0.407407 | 0.50506 | 0.597735 | 0.512356 | 0.498164 |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| tchin_p1 | 4159 | 0.511421 | 0.520317 | -0.00889637 | -0.035351 | 0.0170714 | 0.658041 | 0.352381 | 0.505211 | 0.653042 | 0.5243 | 0.487179 |
| tchin_p2 | 4159 | 0.514547 | 0.520317 | -0.00577062 | -0.0324657 | 0.0192354 | 0.666359 | 0.349875 | 0.508117 | 0.658572 | 0.52647 | 0.491549 |
| tchin_p3 | 4159 | 0.534503 | 0.520317 | 0.0141861 | -0.00841548 | 0.0363068 | 0.724584 | 0.328321 | 0.526452 | 0.699207 | 0.539202 | 0.523581 |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| tchin_p1 | 4178 | 0.515079 | 0.549545 | -0.0344663 | -0.0821146 | 0.0129248 | 0.672038 | 0.323592 | 0.497815 | 0.674007 | 0.54794 | 0.447137 |
| tchin_p2 | 4178 | 0.519387 | 0.549545 | -0.030158 | -0.0754009 | 0.0143609 | 0.720819 | 0.273645 | 0.497232 | 0.723313 | 0.547651 | 0.445502 |
| tchin_p3 | 4178 | 0.51101 | 0.549545 | -0.0385352 | -0.0792245 | 0.00527166 | 0.724739 | 0.250266 | 0.487502 | 0.735998 | 0.541138 | 0.427017 |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| tchin_p1 | 4143 | 0.561429 | 0.59329 | -0.031861 | -0.108376 | 0.042246 | 0.738405 | 0.303264 | 0.520835 | 0.721458 | 0.607226 | 0.442808 |
| tchin_p2 | 4143 | 0.579049 | 0.59329 | -0.0142409 | -0.0890719 | 0.0584118 | 0.788039 | 0.274184 | 0.531112 | 0.762732 | 0.612975 | 0.46999 |
| tchin_p3 | 4143 | 0.549602 | 0.59329 | -0.0436881 | -0.118761 | 0.0287292 | 0.776241 | 0.218991 | 0.497616 | 0.77818 | 0.591811 | 0.401523 |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| tchin_p1 | 4084 | 0.52669 | 0.603085 | -0.0763957 | -0.165781 | 0.0031954 | 0.74665 | 0.192474 | 0.469562 | 0.770813 | 0.58418 | 0.333333 |
| tchin_p2 | 4084 | 0.605289 | 0.603085 | 0.00220372 | -0.0678318 | 0.0666075 | 0.841251 | 0.246761 | 0.544006 | 0.806317 | 0.629213 | 0.505689 |
| tchin_p3 | 4084 | 0.5595 | 0.603085 | -0.0435847 | -0.105797 | 0.0124939 | 0.850183 | 0.117829 | 0.484006 | 0.86288 | 0.594211 | 0.341071 |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |
| tchin_p1 | 0.0136068 | 0.0184139 | 0.00991915 | 0.51327 | 0.801896 | 0.90782 | 0.958531 | 0.0131717 | 0.45294 | 0.498769 | -0.00274261 | 158 | 4220 | -0.0106953 | 0.0136068 | 0.0184139 | 0 |
| tchin_p2 | 0.0136602 | 0.0184443 | 0.00997528 | 0.491943 | 0.781991 | 0.89455 | 0.950948 | 0.016374 | 0.205624 | 0.506401 | 0.0134538 | 158 | 4220 | -0.0140382 | 0.0136602 | 0.0184443 | 0 |
| tchin_p3 | 0.0136426 | 0.018474 | 0.00998138 | 0.513744 | 0.802844 | 0.905687 | 0.960427 | 0.0246697 | 0.0115595 | 0.506647 | 0.0103183 | 158 | 4220 | -0.0173046 | 0.0136426 | 0.018474 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4213 | -0.00844141 | -1.20051e-05 | 3.77818e-05 | 0.323436 | -1.83204 | -0.0221898 | -0.0458065 | -0.00127506 | 0.0753025 |
| tchin_p2 | native | 4213 | -0.0208415 | 6.56962e-06 | 5.8484e-05 | 0.0274746 | -1.79908 | 0.0107721 | -0.0115374 | 0.0314211 | 0.376459 |
| tchin_p3 | native | 4213 | -0.0129582 | -5.4201e-06 | 4.68135e-05 | 0.196349 | -1.80706 | 0.00279898 | -0.0269137 | 0.030877 | 0.865532 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |
| tchin_p1 | 0.0299284 | 0.0388258 | 0.0215365 | 0.513886 | 0.815333 | 0.915262 | 0.963921 | 0.0227327 | 0.0253079 | 0.511421 | 0.010938 | 54 | 840 | -0.0160652 | 0.0305524 | 0.0411828 | 0 |
| tchin_p2 | 0.0300751 | 0.0390637 | 0.0217922 | 0.493473 | 0.788512 | 0.884643 | 0.943271 | 0.0166892 | 0.189049 | 0.514547 | 0.0171028 | 54 | 840 | -0.0187845 | 0.0305538 | 0.0412379 | 0 |
| tchin_p3 | 0.0298449 | 0.0389126 | 0.0216223 | 0.510325 | 0.798481 | 0.900783 | 0.948967 | 0.0104845 | 0.739204 | 0.534503 | 0.0576329 | 54 | 840 | -0.00565693 | 0.0303639 | 0.0409713 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4198 | -0.0542253 | -1.53296e-05 | 0.000583773 | 0.0624611 | -1.16115 | -0.0151409 | -0.0746948 | 0.0391805 | 0.598904 |
| tchin_p2 | native | 4198 | -0.0408392 | -2.24459e-05 | 0.000455475 | 0.0806722 | -0.926726 | 0.219281 | 0.104751 | 0.349792 | 0.000321662 |
| tchin_p3 | native | 4198 | -0.0941947 | 0.000127028 | 0.000946918 | 0.0175435 | -1.04704 | 0.0989651 | 0.0259227 | 0.174208 | 0.00949828 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |
| tchin_p1 | 0.0589252 | 0.074039 | 0.041831 | 0.491663 | 0.812292 | 0.912339 | 0.962601 | 0.0182154 | 0.121838 | 0.515079 | -0.00463818 | 20 | 212 | -0.000552028 | 0.0595763 | 0.0780311 | 0 |
| tchin_p2 | 0.0586346 | 0.0735675 | 0.0429704 | 0.419009 | 0.70748 | 0.818009 | 0.880657 | 0.0641111 | 1.91526e-15 | 0.519387 | -0.00615709 | 20 | 212 | -0.0559131 | 0.0604238 | 0.0801608 | 0 |
| tchin_p3 | 0.059494 | 0.0754295 | 0.0432142 | 0.466651 | 0.755598 | 0.854216 | 0.91496 | 0.0446596 | 1.02972e-07 | 0.51101 | -0.028213 | 20 | 212 | -0.0398879 | 0.0602148 | 0.0795502 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |
| tchin_p1 | 0.104941 | 0.131871 | 0.0746861 | 0.467036 | 0.808229 | 0.910491 | 0.955005 | 0.0508721 | 8.69368e-10 | 0.561429 | 0.0456606 | 13 | 70 | -0.030666 | 0.10171 | 0.130344 | 0 |
| tchin_p2 | 0.109811 | 0.141318 | 0.0828032 | 0.380173 | 0.681184 | 0.786574 | 0.842637 | 0.0951757 | 3.23196e-33 | 0.579049 | 0.0718492 | 13 | 70 | -0.166554 | 0.109431 | 0.138671 | 0 |
| tchin_p3 | 0.105331 | 0.133157 | 0.0786389 | 0.4141 | 0.720885 | 0.802936 | 0.852743 | 0.0616301 | 3.64002e-14 | 0.549602 | -0.00563738 | 13 | 70 | 0.0154507 | 0.0996148 | 0.127395 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
| tchin_p1 | 0.143234 | 0.174771 | 0.10028 | 0.457764 | 0.785889 | 0.896973 | 0.952148 | 0.0550529 | 3.12966e-11 | 0.52669 | -0.0708619 | 12 | 35 | -0.0354586 | 0.140318 | 0.17387 | 0 |
| tchin_p2 | 0.131495 | 0.164461 | 0.0987645 | 0.420898 | 0.674072 | 0.786865 | 0.835449 | 0.0870345 | 1.91337e-27 | 0.605289 | 0.108963 | 12 | 35 | 0.18553 | 0.121812 | 0.154204 | 0 |
| tchin_p3 | 0.141756 | 0.178905 | 0.105036 | 0.416992 | 0.688965 | 0.791748 | 0.851562 | 0.0711606 | 1.75884e-18 | 0.5595 | -0.0454998 | 12 | 35 | 0.0813862 | 0.13104 | 0.163767 | 0 |
