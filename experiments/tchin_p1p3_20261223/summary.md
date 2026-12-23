# P0 batch 3 summary: tchin_p1p3_20261223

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
| tchin_p1 | native | 4220 | -0.00919412 | 2.49812e-07 | 5.9655e-06 | 0.0332491 | -2.61487 | -0.0214684 | -0.0395506 | -0.00585804 | 0.0218178 |
| tchin_p2 | native | 4220 | -0.00758989 | 5.01401e-07 | 4.69528e-06 | 0.00962287 | -2.61071 | -0.0173069 | -0.0332319 | -0.00317194 | 0.0413665 |
| tchin_p3 | native | 4220 | -0.285664 | 3.68737e-05 | 0.000171816 | 0.0370254 | -2.56126 | 0.0321396 | 0.00613984 | 0.0612292 | 0.0530626 |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4156 | 0.0523474 | -0.00245601 | 0.000631322 | 0.305736 | -0.614649 | -0.301093 | -0.563666 | -0.10279 | 0.0122277 |
| tchin_p2 | native | 4156 | -0.00817311 | -0.00169057 | 0.00194764 | 0.883414 | -0.406715 | -0.0931594 | -0.342733 | 0.128836 | 0.442228 |
| tchin_p3 | native | 4156 | 0.000146506 | -0.000845474 | 0.000862462 | 0.995563 | -0.508635 | -0.195079 | -0.427325 | -0.0183683 | 0.068475 |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4096 | 0.0941215 | -0.0078184 | 0.00143082 | 0.249262 | -0.327863 | -0.427471 | -0.819854 | -0.109805 | 0.0194507 |
| tchin_p2 | native | 4096 | 0.0447679 | -0.00577758 | 0.00271545 | 0.542428 | -0.217793 | -0.3174 | -0.644233 | -0.0508127 | 0.0413957 |
| tchin_p3 | native | 4096 | -0.170027 | -0.00274087 | 0.0167722 | 0.3414 | -0.126155 | -0.225762 | -0.577182 | 0.0834162 | 0.19311 |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| tchin_p1 | 4062 | 0.498523 | 0.508124 | -0.00960118 | -0.0292959 | 0.012063 | 0.550388 | 0.444945 | 0.497666 | 0.552683 | 0.506013 | 0.489268 |
| tchin_p2 | 4062 | 0.5032 | 0.508124 | -0.00492368 | -0.0251169 | 0.016002 | 0.54845 | 0.456456 | 0.502453 | 0.546036 | 0.51037 | 0.494577 |
| tchin_p3 | 4062 | 0.510832 | 0.508124 | 0.00270803 | -0.0123154 | 0.0196947 | 0.703973 | 0.311311 | 0.507642 | 0.696455 | 0.513609 | 0.504461 |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| tchin_p1 | 4159 | 0.510219 | 0.520317 | -0.0100986 | -0.0377495 | 0.0156288 | 0.674677 | 0.33183 | 0.503253 | 0.671556 | 0.522735 | 0.484627 |
| tchin_p2 | 4159 | 0.492667 | 0.520317 | -0.0276509 | -0.0553138 | -0.000240442 | 0.632163 | 0.341353 | 0.486758 | 0.644867 | 0.510067 | 0.46107 |
| tchin_p3 | 4159 | 0.52176 | 0.520317 | 0.00144265 | -0.0235634 | 0.0262202 | 0.702865 | 0.325313 | 0.514089 | 0.689348 | 0.53052 | 0.502322 |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| tchin_p1 | 4178 | 0.548109 | 0.549545 | -0.00143609 | -0.0481151 | 0.0450036 | 0.716899 | 0.342189 | 0.529544 | 0.690282 | 0.570735 | 0.497682 |
| tchin_p2 | 4178 | 0.52944 | 0.549545 | -0.0201053 | -0.0631941 | 0.0229835 | 0.729965 | 0.284803 | 0.507384 | 0.723313 | 0.5546 | 0.463668 |
| tchin_p3 | 4178 | 0.536142 | 0.549545 | -0.0134035 | -0.0483485 | 0.0239409 | 0.785714 | 0.231668 | 0.508691 | 0.777884 | 0.555077 | 0.469828 |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| tchin_p1 | 4143 | 0.616944 | 0.59329 | 0.0236544 | -0.0451364 | 0.0972725 | 0.816517 | 0.325816 | 0.571167 | 0.758629 | 0.638562 | 0.549 |
| tchin_p2 | 4143 | 0.58098 | 0.59329 | -0.0123099 | -0.0967958 | 0.0755491 | 0.752238 | 0.331157 | 0.541697 | 0.71832 | 0.621304 | 0.478149 |
| tchin_p3 | 4143 | 0.607772 | 0.59329 | 0.0144823 | -0.0364591 | 0.0678313 | 0.875915 | 0.216617 | 0.546266 | 0.838281 | 0.619925 | 0.544776 |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| tchin_p1 | 4084 | 0.634182 | 0.603085 | 0.031097 | -0.021321 | 0.0977045 | 0.900934 | 0.228871 | 0.564902 | 0.849412 | 0.639666 | 0.603252 |
| tchin_p2 | 4084 | 0.612635 | 0.603085 | 0.00954946 | -0.0693009 | 0.0898629 | 0.840032 | 0.267119 | 0.553576 | 0.797502 | 0.635247 | 0.523579 |
| tchin_p3 | 4084 | 0.600392 | 0.603085 | -0.00269344 | -0.0455436 | 0.0386937 | 0.906212 | 0.135719 | 0.520965 | 0.889569 | 0.614368 | 0.487805 |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |
| tchin_p1 | 0.0135811 | 0.0184002 | 0.00993652 | 0.535545 | 0.821564 | 0.917773 | 0.964692 | 0.0222194 | 0.0305394 | 0.498523 | -0.00469297 | 158 | 4220 | -0.00919412 | 0.0135811 | 0.0184002 | 0 |
| tchin_p2 | 0.0135961 | 0.0183856 | 0.00994707 | 0.52346 | 0.811848 | 0.911611 | 0.962085 | 0.0165595 | 0.195297 | 0.5032 | 0.00492635 | 158 | 4220 | -0.00758989 | 0.0135961 | 0.0183856 | 0 |
| tchin_p3 | 0.0143721 | 0.0207682 | 0.0106152 | 0.532701 | 0.81564 | 0.912085 | 0.961137 | 0.021189 | 0.0445776 | 0.510832 | 0.0166187 | 158 | 4220 | -0.285664 | 0.0143721 | 0.0207682 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4213 | -0.0187421 | -6.82609e-06 | 6.42364e-05 | 0.135069 | -1.82208 | -0.0122256 | -0.0381856 | 0.0106458 | 0.37698 |
| tchin_p2 | native | 4213 | -0.0363348 | 2.57606e-05 | 8.33863e-05 | 0.000459286 | -1.79894 | 0.0109126 | -0.00992192 | 0.0304197 | 0.334629 |
| tchin_p3 | native | 4213 | -0.158023 | 0.000113819 | 0.000389062 | 0.00676246 | -1.78005 | 0.0298026 | -0.000710366 | 0.0609746 | 0.0945733 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |
| tchin_p1 | 0.0299488 | 0.0390235 | 0.0216774 | 0.54403 | 0.832423 | 0.92357 | 0.967719 | 0.0296238 | 0.00120404 | 0.510219 | 0.00692086 | 54 | 840 | -0.0216159 | 0.0306281 | 0.0412952 | 0 |
| tchin_p2 | 0.0302195 | 0.0393591 | 0.0219099 | 0.507239 | 0.802991 | 0.90292 | 0.951104 | 0.018238 | 0.119795 | 0.492667 | -0.027648 | 54 | 840 | -0.0391813 | 0.0308634 | 0.0416487 | 0 |
| tchin_p3 | 0.0309782 | 0.0416057 | 0.022529 | 0.525516 | 0.813672 | 0.903394 | 0.950629 | 0.0194237 | 0.0821732 | 0.52176 | 0.0304208 | 54 | 840 | -0.134156 | 0.0313616 | 0.0435103 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |
| tchin_p1 | native | 4198 | -0.0131753 | -0.000185323 | 0.000328287 | 0.60707 | -1.19003 | -0.0440257 | -0.102208 | 0.00566408 | 0.100715 |
| tchin_p2 | native | 4198 | -0.0901084 | 0.000139305 | 0.000814025 | 0.00768545 | -0.904968 | 0.241039 | 0.0603444 | 0.451452 | 0.0187978 |
| tchin_p3 | native | 4198 | -0.152992 | 8.6516e-05 | 0.0017902 | 0.0906815 | -1.06519 | 0.0808147 | 0.00137662 | 0.173668 | 0.0672357 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |
| tchin_p1 | 0.0576976 | 0.0725832 | 0.0408637 | 0.495712 | 0.823249 | 0.924488 | 0.96808 | 0.0276653 | 0.0031761 | 0.548109 | 0.0635816 | 20 | 212 | 0.030343 | 0.0588834 | 0.076817 | 0 |
| tchin_p2 | 0.0595164 | 0.0752885 | 0.0431157 | 0.453788 | 0.768223 | 0.8697 | 0.916389 | 0.0473517 | 1.28208e-08 | 0.52944 | 0.0164251 | 20 | 212 | -0.0727196 | 0.0614943 | 0.0807962 | 0 |
| tchin_p3 | 0.0594701 | 0.0774296 | 0.0437139 | 0.477608 | 0.792044 | 0.884945 | 0.931634 | 0.0316531 | 0.000434413 | 0.536142 | 0.0208064 | 20 | 212 | -0.267567 | 0.0620151 | 0.0878281 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |
| tchin_p1 | 0.0985342 | 0.123338 | 0.0703747 | 0.483157 | 0.821222 | 0.926372 | 0.96078 | 0.0353666 | 5.95097e-05 | 0.616944 | 0.16339 | 13 | 70 | 0.113392 | 0.0944695 | 0.120892 | 0 |
| tchin_p2 | 0.10182 | 0.127216 | 0.0742621 | 0.403032 | 0.720645 | 0.835419 | 0.89437 | 0.0808806 | 4.26448e-24 | 0.58098 | 0.0910706 | 13 | 70 | 0.0294304 | 0.100397 | 0.126487 | 0 |
| tchin_p3 | 0.100313 | 0.12669 | 0.0737399 | 0.467998 | 0.792108 | 0.87873 | 0.924447 | 0.0336314 | 0.000161239 | 0.607772 | 0.123451 | 13 | 70 | 0.0663261 | 0.0981497 | 0.12406 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
| tchin_p1 | 0.13238 | 0.163411 | 0.0945038 | 0.485107 | 0.809814 | 0.920898 | 0.967773 | 0.0327469 | 0.000298997 | 0.634182 | 0.177572 | 12 | 35 | 0.0831335 | 0.129588 | 0.163611 | 0 |
| tchin_p2 | 0.133531 | 0.167803 | 0.0969617 | 0.443359 | 0.730957 | 0.848145 | 0.906494 | 0.0658368 | 7.0296e-16 | 0.612635 | 0.130455 | 12 | 35 | 0.0630907 | 0.131108 | 0.165389 | 0 |
| tchin_p3 | 0.143589 | 0.185713 | 0.11732 | 0.448486 | 0.751953 | 0.855225 | 0.908691 | 0.0455016 | 8.29696e-08 | 0.600392 | 0.0654537 | 12 | 35 | -0.0506749 | 0.143699 | 0.175143 | 0 |
