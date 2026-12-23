# P0 batch 2 summary: p0_b2_20261223T045956

확인 구간(D) 성적만 포함, P 미사용

- Selection criterion: per fold, on that fold's own search segment only: residual_t models minimize search MSE of loc; native-distribution models (garch_t, arimax) minimize search mean NLL of their native distribution; ties break to the earliest config in baseline.yaml order
- Block-length rule: circular moving-block bootstrap on date-ordered loss differentials vs hist_mean, block_len = max(5, h), n_boot 2000, seed 0; HAC (Newey-West) with h; sensitivity at block_len 5, 20, 60, 120
- dist_source `residual_t` = 잔차 보정 분포 (Student-t fit to the train-only fit's out-of-sample search residuals); `native` = the model's own distribution.
- R²_OOS and the NLL difference are relative to hist_mean on the same rows. Differentials are model loss minus hist_mean loss (negative = better than hist_mean).
- Every number below is formatted by code from metrics.csv (6 significant digits).

## Primary: R²_OOS and NLL vs hist_mean (h = 1, 60, 120)

### h=1

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4220 | 0 | 0 | 0 | nan | -2.5934 | 0 | 0 | 0 | nan |
| itransformer | residual_t | 4220 | -0.085201 | 2.14296e-05 | 3.64876e-05 | 1.59301e-13 | -2.5478 | 0.0455965 | 0.0348347 | 0.0573469 | 4.67349e-14 |
| tcn | residual_t | 4220 | -0.0110325 | 1.48495e-06 | 6.0789e-06 | 0.000384676 | -2.58686 | 0.00653562 | 0.00292014 | 0.0100376 | 0.000133448 |
| timexer | residual_t | 4220 | -0.0994165 | 2.56106e-05 | 4.15228e-05 | 3.33023e-15 | -2.54459 | 0.048806 | 0.0380188 | 0.0593412 | 1.15477e-18 |

### h=60

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4156 | 0 | 0 | 0 | nan | -0.313555 | 0 | 0 | 0 | nan |
| itransformer | residual_t | 4156 | -0.19842 | 0.00100141 | 0.00603783 | 0.0116387 | -0.203491 | 0.110064 | 0.00118741 | 0.231791 | 0.0629572 |
| tcn | residual_t | 4156 | -0.511916 | 0.00151245 | 0.0166781 | 0.037359 | 0.248561 | 0.562116 | 0.18222 | 1.06015 | 0.0140963 |
| timexer | residual_t | 4156 | -0.11226 | 0.000289996 | 0.00341615 | 0.0223937 | -0.129216 | 0.184339 | 0.0612123 | 0.327732 | 0.00656741 |

### h=120

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4096 | 0 | 0 | 0 | nan | 0.0996076 | 0 | 0 | 0 | nan |
| itransformer | residual_t | 4096 | -0.209899 | 0.00173254 | 0.011913 | 0.0173807 | 0.398967 | 0.29936 | 0.0418296 | 0.623059 | 0.0258784 |
| tcn | residual_t | 4096 | -0.466018 | -0.000526702 | 0.0319455 | 0.106379 | 1.05868 | 0.959076 | 0.364601 | 1.66197 | 0.00417272 |
| timexer | residual_t | 4096 | -0.150587 | -6.12619e-07 | 0.00911951 | 0.0608232 | 0.454748 | 0.35514 | 0.00899679 | 0.831472 | 0.0973972 |

## Direction (binary up/down) vs always calling up

### h=1

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4062 | 0.508124 | 0.508124 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.508124 | nan |
| itransformer | 4062 | 0.506647 | 0.508124 | -0.0014771 | -0.0209257 | 0.0196947 | 0.544574 | 0.467467 | 0.506021 | 0.538651 | 0.513711 | 0.498399 |
| tcn | 4062 | 0.512063 | 0.508124 | 0.00393895 | -0.0130478 | 0.0206795 | 0.690891 | 0.327327 | 0.509109 | 0.68193 | 0.514801 | 0.506192 |
| timexer | 4062 | 0.501969 | 0.508124 | -0.0061546 | -0.0275726 | 0.0147772 | 0.487888 | 0.516517 | 0.502202 | 0.485721 | 0.51039 | 0.494016 |

### h=5

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4159 | 0.520317 | 0.520317 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.520317 | nan |
| itransformer | 4159 | 0.485213 | 0.520317 | -0.0351046 | -0.0654063 | -0.00432195 | 0.518484 | 0.449123 | 0.483804 | 0.534023 | 0.505178 | 0.462332 |
| tcn | 4159 | 0.495071 | 0.520317 | -0.0252465 | -0.0560231 | 0.00432796 | 0.583179 | 0.399499 | 0.491339 | 0.591488 | 0.513008 | 0.469099 |
| timexer | 4159 | 0.485934 | 0.520317 | -0.0343833 | -0.0649195 | -0.00528372 | 0.567006 | 0.397995 | 0.4825 | 0.583794 | 0.505354 | 0.458694 |

### h=20

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4178 | 0.549545 | 0.549545 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.549545 | nan |
| itransformer | 4178 | 0.488272 | 0.549545 | -0.0612733 | -0.103644 | -0.0179452 | 0.678571 | 0.256111 | 0.467341 | 0.707994 | 0.526707 | 0.395082 |
| tcn | 4178 | 0.537338 | 0.549545 | -0.0122068 | -0.0574497 | 0.0332755 | 0.758275 | 0.2678 | 0.513038 | 0.746529 | 0.558192 | 0.475921 |
| timexer | 4178 | 0.508856 | 0.549545 | -0.0406893 | -0.0914373 | 0.010298 | 0.652439 | 0.333688 | 0.493063 | 0.658688 | 0.544331 | 0.440393 |

### h=60

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4143 | 0.59329 | 0.59329 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.59329 | nan |
| itransformer | 4143 | 0.510017 | 0.59329 | -0.083273 | -0.161242 | -0.013034 | 0.721725 | 0.201187 | 0.461456 | 0.753077 | 0.56859 | 0.331378 |
| tcn | 4143 | 0.555636 | 0.59329 | -0.0376539 | -0.129164 | 0.0557688 | 0.694467 | 0.353116 | 0.523791 | 0.675115 | 0.610297 | 0.442051 |
| timexer | 4143 | 0.525223 | 0.59329 | -0.0680666 | -0.147013 | 0.0101436 | 0.739219 | 0.213056 | 0.476138 | 0.758629 | 0.57811 | 0.359 |

### h=120

| model | dir_n | dir_hit_rate | dir_always_up_rate | dir_hit_edge | dir_hit_edge_ci_lo | dir_hit_edge_ci_hi | dir_hit_rate_when_up | dir_hit_rate_when_down | dir_balanced_accuracy | dir_called_up_rate | dir_precision_up | dir_precision_down |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 4084 | 0.603085 | 0.603085 | 0 | 0 | 0 | 1 | 0 | 0.5 | 1 | 0.603085 | nan |
| itransformer | 4084 | 0.528404 | 0.603085 | -0.0746817 | -0.148139 | -0.0129714 | 0.830288 | 0.0697101 | 0.449999 | 0.86998 | 0.57557 | 0.212806 |
| tcn | 4084 | 0.528404 | 0.603085 | -0.0746817 | -0.19981 | 0.043095 | 0.678441 | 0.300432 | 0.489436 | 0.686827 | 0.595722 | 0.380766 |
| timexer | 4084 | 0.543585 | 0.603085 | -0.0595005 | -0.142024 | 0.0115144 | 0.815672 | 0.130167 | 0.472919 | 0.837169 | 0.587599 | 0.317293 |

## Auxiliary

### h=1

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0135213 | 0.0183162 | 0.00992891 | 0.512559 | 0.786493 | 0.878436 | 0.930569 | 0.0196084 | 0.0769058 | 0.508124 | 0 | 158 | 4220 | 0 | 0.0135213 | 0.0183162 | 0 |
| itransformer | 0.0141034 | 0.0190805 | 0.0103566 | 0.499289 | 0.770616 | 0.868957 | 0.922275 | 0.0219141 | 0.0342252 | 0.506647 | 0.0120757 | 158 | 4220 | -0.085201 | 0.0141034 | 0.0190805 | 0 |
| tcn | 0.0135888 | 0.0184169 | 0.00998195 | 0.509242 | 0.782701 | 0.877251 | 0.929384 | 0.0194952 | 0.0798394 | 0.512063 | 0.019557 | 158 | 4220 | -0.0110325 | 0.0135888 | 0.0184169 | 0 |
| timexer | 0.0141578 | 0.0192051 | 0.0103845 | 0.500474 | 0.772986 | 0.869905 | 0.92109 | 0.0229178 | 0.023393 | 0.501969 | 0.00440533 | 158 | 4220 | -0.0994165 | 0.0141578 | 0.0192051 | 0 |

### h=5

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4213 | 0 | 0 | 0 | nan | -1.80985 | 0 | 0 | 0 | nan |
| itransformer | residual_t | 4213 | -0.133428 | 0.000126046 | 0.000276938 | 2.45554e-07 | -1.74938 | 0.060474 | 0.0397074 | 0.0812978 | 1.84514e-08 |
| tcn | residual_t | 4213 | -0.0353511 | 2.455e-05 | 8.25028e-05 | 0.00139597 | -1.788 | 0.0218566 | 0.0105009 | 0.0337602 | 0.000447516 |
| timexer | residual_t | 4213 | -0.130438 | 0.000128136 | 0.000263079 | 4.09092e-09 | -1.73537 | 0.0744835 | 0.0486296 | 0.10002 | 2.17058e-08 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.029767 | 0.0386629 | 0.0215125 | 0.495846 | 0.781154 | 0.873249 | 0.929979 | 0.0150765 | 0.290762 | 0.520317 | 0 | 54 | 840 | 0 | 0.0303918 | 0.040856 | 0 |
| itransformer | 0.031457 | 0.0411615 | 0.0227621 | 0.475196 | 0.767861 | 0.860907 | 0.920959 | 0.0352314 | 5.59277e-05 | 0.485213 | -0.0324413 | 54 | 840 | -0.132428 | 0.0318276 | 0.0434771 | 0 |
| tcn | 0.030264 | 0.0393404 | 0.0218847 | 0.485402 | 0.774033 | 0.865417 | 0.922858 | 0.0287375 | 0.0018631 | 0.495071 | -0.0176049 | 54 | 840 | -0.0283448 | 0.0307357 | 0.0414309 | 0 |
| timexer | 0.0318785 | 0.0411072 | 0.0229755 | 0.467363 | 0.754094 | 0.857109 | 0.913601 | 0.0317499 | 0.000400264 | 0.485934 | -0.0354722 | 54 | 840 | -0.110766 | 0.032467 | 0.0430593 | 0 |

### h=20

| model | dist_source | n | r2_oos | se_diff_ci_lo | se_diff_ci_hi | se_diff_hac_p | nll | nll_diff_vs_hist_mean | nll_diff_ci_lo | nll_diff_ci_hi | nll_diff_hac_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | residual_t | 4198 | 0 | 0 | 0 | nan | -1.14601 | 0 | 0 | 0 | nan |
| itransformer | residual_t | 4198 | -0.115221 | 0.000358087 | 0.000835929 | 1.16589e-06 | -1.07204 | 0.0739638 | 0.0401627 | 0.107857 | 2.64256e-05 |
| tcn | residual_t | 4198 | -0.154918 | 0.000241267 | 0.00153199 | 0.0156215 | -1.07707 | 0.068934 | 0.0208932 | 0.127687 | 0.0107675 |
| timexer | residual_t | 4198 | -0.146253 | 0.000346615 | 0.0012605 | 0.00112256 | -1.07985 | 0.0661536 | 0.0272333 | 0.104915 | 0.000681124 |

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.0572523 | 0.0721097 | 0.0408632 | 0.465698 | 0.762744 | 0.870176 | 0.927108 | 0.0253098 | 0.00907177 | 0.549545 | 0 | 20 | 212 | 0 | 0.0588049 | 0.0780096 | 0 |
| itransformer | 0.0602784 | 0.0761508 | 0.0432479 | 0.438542 | 0.729871 | 0.841115 | 0.904955 | 0.0447821 | 9.39049e-08 | 0.488272 | -0.0714743 | 20 | 212 | -0.0964756 | 0.0616218 | 0.081686 | 0 |
| tcn | 0.060693 | 0.0774942 | 0.0435177 | 0.414245 | 0.71272 | 0.839209 | 0.900191 | 0.0625432 | 1.01865e-14 | 0.537338 | 0.0298244 | 20 | 212 | -0.117902 | 0.0622419 | 0.0824802 | 0 |
| timexer | 0.0605936 | 0.077203 | 0.043498 | 0.438066 | 0.725345 | 0.83778 | 0.905193 | 0.0486817 | 4.37859e-09 | 0.508856 | -0.0145578 | 20 | 212 | -0.118497 | 0.0620899 | 0.0825022 | 0 |

### h=60

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.101122 | 0.126699 | 0.0743519 | 0.452599 | 0.73051 | 0.835178 | 0.884504 | 0.065506 | 5.99876e-16 | 0.59329 | 0 | 13 | 70 | 0 | 0.0993441 | 0.128391 | 0 |
| itransformer | 0.110302 | 0.138701 | 0.0806687 | 0.365736 | 0.645091 | 0.769731 | 0.845284 | 0.089658 | 1.60874e-29 | 0.510017 | -0.0878138 | 13 | 70 | -0.141082 | 0.106187 | 0.137149 | 0 |
| tcn | 0.115405 | 0.155789 | 0.0883621 | 0.361886 | 0.5936 | 0.688643 | 0.7577 | 0.127082 | 5.72237e-59 | 0.555636 | 0.0499082 | 13 | 70 | -0.535066 | 0.113568 | 0.159073 | 0 |
| timexer | 0.106792 | 0.133622 | 0.0790846 | 0.372233 | 0.630173 | 0.744466 | 0.824591 | 0.114041 | 1.53672e-47 | 0.525223 | -0.0547851 | 13 | 70 | -0.0897895 | 0.10232 | 0.134031 | 0 |

### h=120

| model | mae | rmse | crps | coverage_50 | coverage_80 | coverage_90 | coverage_95 | pit_ks_stat | pit_ks_pvalue | directional_accuracy | mcc | direction_excluded | n_nonoverlap | r2_oos_nonoverlap | mae_nonoverlap | rmse_nonoverlap | n_unconverged_fits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hist_mean | 0.138781 | 0.17169 | 0.102501 | 0.454102 | 0.733398 | 0.820312 | 0.87207 | 0.0447402 | 1.45819e-07 | 0.603085 | 0 | 12 | 35 | 0 | 0.138239 | 0.170867 | 0 |
| itransformer | 0.151201 | 0.188851 | 0.112267 | 0.375244 | 0.634521 | 0.744873 | 0.812256 | 0.0876109 | 8.36123e-28 | 0.528404 | -0.145474 | 12 | 35 | -0.270476 | 0.150997 | 0.192594 | 0 |
| tcn | 0.158509 | 0.207881 | 0.122836 | 0.328125 | 0.536133 | 0.634277 | 0.709961 | 0.149957 | 7.13414e-81 | 0.528404 | -0.0222877 | 12 | 35 | -0.342639 | 0.163431 | 0.197988 | 0 |
| timexer | 0.150361 | 0.184164 | 0.111119 | 0.311768 | 0.59082 | 0.704346 | 0.777588 | 0.116789 | 3.93811e-49 | 0.543585 | -0.0717718 | 12 | 35 | -0.164914 | 0.15 | 0.184419 | 0 |
