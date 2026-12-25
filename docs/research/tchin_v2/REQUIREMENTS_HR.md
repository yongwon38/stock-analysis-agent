# HR-CHIN v1.0 요구사항 목록 (REQUIREMENTS_HR)

명세의 문장·항목·표·수식을 원문 그대로 옮기고 처리 상태를 적은 목록이다. 원문과 다르면 원문이 우선한다.

- `HR-SPEC`: `HR-CHIN_v1.0_개발및실험명세.md`
- `HR-PAPER`: `HR-CHIN_v1.0_논문초안.pdf`. 글자를 추출하면 한글이 빠져 목록으로 옮기지 못했다. 논문은 PDF 화면으로 전체를 읽었다.
- 상태: 전제(설명·인용), 실행(코드와 결과가 있음), 조건 미충족으로 보류(원문이 정한 조건을 만족하지 못함), 보류,
  변경(`DEVIATIONS.md`에 기록).
- 논문이 명세보다 구체적으로 요구하는 항목도 실행했다: 벌점 없음·벌점·보정 예측의 분리 저장(§3.2, `predictions.parquet`), 재적합 잔차와
  표본외 잔차의 분포 비교(§3.1, `residual_shift.csv`), 전체 순전파 섭동(§4.3, `perturbation.csv`), ETF 목표(§6, `hr/etf.py`),
  파라미터 수·최대 메모리·예측 시간·매일 갱신 시간(`resources.csv`, `latency.csv`, `manifest.json`).
- 코드 경로는 `src/tchin/` 기준이다. 결과는 `docs/research/s0/hr_chin_results.md`에 있다.


## §0

### HR-SPEC-§0-01
> **Hierarchical Residual CHIN (Teacher-Free)**  
> 2026-12-25 | RA-TCHIN v2.1 후속 연구 후보 | 연구 설계 / 구현 지침

상태: 전제

### HR-SPEC-§0-02
> > 핵심 목표: 단일 종목 금융 시계열의 약한 조건부 평균 신호를 보존하고, 명시적 상호작용이 실제로 제공하는 표본외 추가 예측력을 검증한다. 성능이 최우선이며 복잡도·해석력·운영비는 예측력의 검증 이후 판단한다. 지식 증류(KD), LightGBM 교사, pseudo-label, 교사 표현 모사 및 교사 loss는 금지한다. 기존 자료에서 관찰한 결과와 본 문서의 연구 가설을 분리하며 HR-CHIN 자체의 신규 실험 성과는 아직 없다.

상태: 전제


## §1

### HR-SPEC-§1-01
> 출처: 내부 자료 「RA-TCHIN 성능 원인 분석 보고서」(2026-12-25), 기존 「RA-TCHIN v2.1 개발 및 실험 명세」. 원본 코드와 실험 prediction/log 파일은 이번 문서 작성 시점에 독립적으로 재실행하지 않았다. 숫자는 보고서 결과를 인용한다.

상태: 전제 | 기존 결과 재인용


## §1.1

### HR-SPEC-§1.1-01
> | 예측 시계(거래일) | R0 OOS R² | R1-희소 OOS R² | R1-희소 historical mean 동일 비율 |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.1-02
> | 1 | +1.02% | 0.00% | 100% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.1-03
> | 5 | +0.41% | 0.00% | 100% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.1-04
> | 20 | −0.49% | +0.05% | 59% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.1-05
> | 60 | −1.56% | +1.13% | 6% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.1-06
> | 120 | −1.98% | −2.03% | 94% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.1-07
> 비교 기준은 과거평균이며 평가 구간은 2007-10-05~2024-12-18의 17개 구간. 2024-12-19 이후는 잠금 테스트로 유지됐다. R0의 1일 R² +1.02%는 RMSE 약 0.51% 감소이며 17개 중 14개 구간에서 우위. 독립적인 확증 검정 결과는 아직 없음. R1-희소 20일 p=0.89, 60일 p=0.62(보고서 값, 검정 방식 재확인 필요). 60일의 R² +1.13%는 2008-10~2009-10 구간을 빼면 −0.56%. 위기 제외는 진단이지 주평가가 아니다. 120일은 94%의 origin에서 예측이 동일하면서 손실이 악화되어 correction이 활성화된 소수 날짜의 위험을 조사해야 한다.

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.1-08
> 주의: 실제 데이터에서 실행한 것은 R0와 R1-희소이며 **논문 방식의 R1은 아직 실제 데이터 평가 미실시**. R0 결과 경로에 g22, 논문 방식 R1은 33개 그룹만 지원된다는 보고가 있다. 희소 R1의 정확한 입력 구성 또한 동일 기초 데이터, target, split, 날짜, preprocess에서 재확인해야 한다. 현재 비교는 아키텍처만의 차이라고 확정할 수 없다.

상태: 전제 | 기존 결과 재인용


## §1.2

### HR-SPEC-§1.2-01
> | 3% planted R² 신호 | 논문 방식 새 R1 | R1-희소 |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-02
> | 최근 5일 수익률 | 93% | 78% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-03
> | NVDA × 환율 | 6% | 31% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-04
> | 시장 국면별 부호 | 9% | 22% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-05
> | 비선형 시차 | −22% | 38% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-06
> | 판정값(중앙값) | 7.7% | 34.6% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-07
> - 신호 없는 합성 데이터에서 10개 설정 중 최고 설정은 검증 R² 0.1~1.3% 개선처럼 보였다. 실제 찾는 신호는 1~3%로 같은 규모.

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-08
> - NVDA×환율의 5개 구간 회수율은 4%, 39%, 37%, −63%, 64%. 첫 구간에서 고차 lag·작은 batch가 선택되었고, null에도 큰 가짜 패턴이 관찰되었다.

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-09
> - 고정 설정의 이전 진단은 최근 5일 신호의 보정 전 회수율 77%였으나 새 선택 절차에서 −584%. 평가 날짜가 달라 동일 조건 비교를 다시 해야 한다.

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-10
> - Gated main 비교 모델의 회수율은 −1%; R2 첫 진단도 거의 R1과 같았다. 곧바로 더 큰 attention/loop로 확장할 근거는 없다.

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.2-11
> - 씨앗 하나로 수행됐고 합성 oracle 및 actual target의 신호가 다른 점을 유의. 50% 회수율은 경험적 stage gate이지 모집단 보증이 아니다.

상태: 전제 | 기존 결과 재인용


## §1.3

### HR-SPEC-§1.3-01
> | R0 OOS R² | 1일 | 5일 | 20일 | 60일 | 120일 |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.3-02
> | 앞 8개 구간 | 1.50% | 1.14% | −0.15% | 2.53% | 5.01% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.3-03
> | 뒤 9개 구간 | 0.37% | −0.49% | −0.84% | −5.92% | −8.92% |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.3-04
> | 비중첩 결과(전체 OOS) | 4,220 | 842 | 209 | 69 | 34 |

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.3-05
> R1-희소의 validation-to-next-window 순위 상관은 20일 −0.18, 60일 0.04, 120일 −0.11. 60일에서 CHIN shrink 계수는 17개 모두 1인데 개별 R²는 −26.5%~20.4%. 장기 baseline 오차 중 구간 전체 방향 성분은 60일 21%, 120일 39%로 보고됐다. 전후 성능 열화는 regime drift 가설의 근거이나 회귀계수 변화의 직접 증명은 아니다.

상태: 전제 | 기존 결과 재인용

### HR-SPEC-§1.3-06
> 독립 일별 수익률의 단순 모형 아래 누적 타깃 $y_{t,h}=\sum_{k=1}^h r_{t+k}$의 상관은 lag $k<h$에서 $(h-k)/h$이다. 비중첩 표본 수는 대략적인 지표일 뿐 loss differential의 유효표본수나 유의성 임계값은 아니다. 보고서의 필요한 R² 어림값을 검정 기준으로 사용하지 않는다.

상태: 전제 | 기존 결과 재인용


## §1.4

### HR-SPEC-§1.4-01
> | 원인 | 근거 | 확증 실험 |

상태: 전제

### HR-SPEC-§1.4-02
> | 선택 과적합 | null에서 best 설정이 양의 R², 고정/선택 차이 | 동일 날짜·seed의 fixed config vs robust selection |

상태: 전제

### HR-SPEC-§1.4-03
> | 선형 신호 소실 | R0 1일 양의 R², 희소 R1 correction=0 | raw / penalized / calibrated 예측 및 분해 |

상태: 전제

### HR-SPEC-§1.4-04
> | 약신호 상호작용 추정 실패 | 선형 회수 93%, 곱 6%, context 9% | direct planted-feature ridge → basis → explicit → dynamic |

상태: 전제

### HR-SPEC-§1.4-05
> | 정보량 부족 | 중첩 장기 타깃 및 제한된 dev windows | 장기 별도 평가, 패널 transfer |

상태: 전제

### HR-SPEC-§1.4-06
> | 국면 변화 | 후반 OOS 악화, calibration 불안정 | 시간 가중치 및 rolling fit 대조, pooled calibration |

상태: 전제

### HR-SPEC-§1.4-07
> | 데이터·구현 혼입 | 내검증 전처리 누수 수정 후 120일 +2.27%→−2.03% | split마다 scaler/feature/target maturity 감사 |

상태: 전제

### HR-SPEC-§1.4-08
> 정규화 실패와 calibration 실패, 설계 표현력과 optimizer 실패는 서로 다르다. 기존 코드를 수정할 때 각 원인에 대응하는 실험을 하나씩 변경한다.

상태: 전제


## §2

### HR-SPEC-§2-01
> **연구 질문:** 약신호 금융 시계열에서 검증된 선형 잔차 경로를 고정한 계층적 보정, 낮은 분산의 모델 선택, 그리고 여러 자산에서의 부분풀링 학습이 기준선 대비 일반화 성능 및 상호작용 회수율을 개선하는가?

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-02
> HR-CHIN은 RA-TCHIN을 즉시 대체하는 확정 모델이 아니라 후보군의 단계적 구성이다. 초기 버전은 attention과 loop를 사용하지 않는다. 단순 모형 → 저차 명시적 상호작용 → 시차·국면 → attention 순서; Multi-Asset은 별도의 실험 축이다.

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-03
> | 설계 | 정책 |

상태: 전제 | 표 머리글

### HR-SPEC-§2-04
> | historical mean / zero-return | 기준선 유지 |

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-05
> | 검증된 R0 | 독립 경로 및 fallback, 시계별 채택 |

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-06
> | 비선형 주효과 | 별도 잔차 branch |

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-07
> | signed 정적 pair | 저차 명시적 곱 |

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-08
> | lag/context pair | 정적 성공 후 |

상태: 조건 미충족으로 보류 | 합성시험까지 실행. 실제 자료 보류

### HR-SPEC-§2-09
> | attention/multi-scale/loop | 후순위 |

상태: 조건 미충족으로 보류 | 코드는 ra/axial.py에 있음. 실행 안 함

### HR-SPEC-§2-10
> | pooled panel | R0 및 정적 pair에서 먼저 검증 |

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-11
> | teacher/KD/LGBM teacher | 금지 |

상태: 실행 | hr/single.py, hr/panel.py

### HR-SPEC-§2-12
> | distribution/거래 평가 | mean 평가와 분리 |

상태: 실행 | 매매 평가는 trading.csv로 분리. 분포는 평균 모델 채택 뒤


## §3

### HR-SPEC-§3-01
> 자산 $i$, origin $t$, 미리 고정한 거래소 cutoff $\mathcal F_t$, horizon $h\in\{1,5,20,60,120\}$ 거래일에 대해:

상태: 실행 | ra/features.py, hr/features.py, hr/core.py

### HR-SPEC-§3-02
> $$
> X_{i,t}\in\mathbb R^{L\times F},\quad M_{i,t}\in\{0,1\}^{L\times F},\quad
> A_{i,t}\in\mathbb R_+^{L\times F},\quad
> y_{i,t,h}=\log(P_{i,t+h}/P_{i,t}).
> $$

상태: 실행 | ra/features.py, hr/features.py, hr/core.py

### HR-SPEC-§3-03
> M은 사용 가능 정보, A는 최신 확정정보의 age. 수정주가로 총수익률을 학습할지 거래 가능한 실제 종가를 학습할지 사전 고정한다. 로그수익률 평균의 지수변환이 가격 기대값이라고 주장하지 않는다. 데이터는 target 수익률, 관련 기업, ETF, 환율, 공포지표, 유가, 금, 금리 등이며 국가별 거래시각, 휴장, 공표 vintage, 기업행사, 레버리지 상품 차이를 반영한다.

상태: 실행 | ra/features.py, hr/features.py, hr/core.py

### HR-SPEC-§3-04
> - 한국 종가 cutoff 직후 예측이라면 미국 해당 날짜 종가가 아직 미확정일 수 있다. 최신 확정값만 as-of join.

상태: 실행 | ra/features.py, hr/features.py, hr/core.py

### HR-SPEC-§3-05
> - Train/selection/calibration 모두 label_end≤해당 cutoff. 데이터 수집 시점이 아닌 실제 공표 availability를 확인.

상태: 실행 | ra/features.py, hr/features.py, hr/core.py

### HR-SPEC-§3-06
> - Scaling, imputation, winsorization, feature screening, lag basis, interaction centering은 각 내부/외부 fit의 적법 train만 이용.

상태: 실행 | ra/features.py, hr/features.py, hr/core.py

### HR-SPEC-§3-07
> - 초기 비교에서 기존 L 및 변수 그룹을 고정하여 이전 모델 차이를 고립. 22/33그룹 동일 데이터 재현 후 대표 최근 1/5/20일 수익률 및 5/20일 변동성을 보존. L=60/120 및 recency decay는 후속 독립 실험.

상태: 실행 | 22·33개 그룹 재현(hr/reproduce.py). 입력 L=60은 이전 실험 결과(ra_tchin_g22_l60)를 씀

### HR-SPEC-§3-08
> - 결측은 0 수익률과 구분; mask/age 함께 사용. 모든 candidate가 동일 평가 origin을 공유하도록 complete prediction contract 강제. 예측 불가 시 모델이 정의한 fallback 사용.

상태: 실행 | ra/features.py, hr/features.py, hr/core.py

### HR-SPEC-§3-09
> - 저장 schema: asset_id, exchange, origin_ts, cutoff_ts, horizon, label_end_ts, feature_available_ts, valid_mask, age, target, universe_version, snapshot_hash.

상태: 실행 | 단일 종목 artifacts/predictions.parquet, 다종목 artifacts/panel_records.parquet. feature_available_ts는 관측 기록의 available_at에서 계산


## §3.1

### HR-SPEC-§3.1-01
> $$
> m_{i,t,h}=\frac{1}{|\mathcal I_{i,t,h}|}\sum_{s\in\mathcal I_{i,t,h}}y_{i,s,h},
> \quad \mathcal I_{i,t,h}=\{s:s+h\le t,\ s\in\text{allowed history}\}.
> $$

상태: 실행 | hr/core.py block_level, hr/panel.py levels

### HR-SPEC-§3.1-02
> 기존 기준선의 실제 정의를 먼저 재현한다. 기초 신규 종목은 학습 이력 부족 시 사전 정의된 zero-return 또는 shrinkage pooled mean을 fallback으로 사용. 비교 benchmark를 중간에 변경하지 않는다.

상태: 실행 | hr/core.py block_level, hr/panel.py levels


## §4.1

### HR-SPEC-§4.1-01
> $$
> \hat\mu_{i,t,h}=m_{i,t,h}
> +\lambda_{L,h}\ell_{i,t,h}
> +\lambda_{N,h}n_{\theta_N,h}(X_{i,t})
> +\lambda_{C,h}c_{\theta_C,h}(X_{i,t}).
> $$

상태: 실행 | hr/single.py

### HR-SPEC-§4.1-02
> - Stage L: R0의 Ridge / Elastic Net linear skip $\ell=\beta_h^\top z_{i,t}$ (z는 exact lag/statistic 및 mask).

상태: 실행 | hr/single.py

### HR-SPEC-§4.1-03
> - Stage N: variable-wise nonlinear main effect $n=\sum_j a_{j,h}(u_{i,t,j})$, 초기에는 univariate spline/GAM 또는 작은 MLP(예: width 4/8, shared optional).

상태: 실행 | hr/single.py

### HR-SPEC-§4.1-04
> - Stage C: 명시적 signed CHIN pair $c=\sum_{(j,k)\in\mathcal E}I_{jk}$.

상태: 실행 | hr/single.py

### HR-SPEC-§4.1-05
> - $\lambda_{L,h},\lambda_{N,h},\lambda_{C,h}$는 과거 OOF calibration에서 0~1로 제약한다. 각 시계에 대해 MSE 목표와 동일 baseline; R0가 근거 부족이면 $\lambda_L=0$ 허용. R0가 검증된 시계에서는 이전 stage 예측을 수정하지 않고 새 correction만 축소한다.

상태: 실행 | hr/single.py

### HR-SPEC-§4.1-06
> 중요: 기존 R0와 희소 R1을 단순히 더하지 않는다. 두 correction이 동일한 신호를 중복 반영할 수 있고 장기 시계 성능을 악화시킨다는 내부 결과가 있다. R0는 별도 train/validation/calibration으로 확정한 full prediction이며 CHIN은 **그 이후 실제 관측 잔차**를 학습한다. Stage N이 통과하지 않아도 R0+정적 pair 직접 대조는 허용하여 interaction-only 신호를 놓치지 않는다.

상태: 실행 | R0-locked: 저장된 R0와 차이 0인 예측 위에 H1·H2·H3을 얹은 판(R0+…)


## §4.2

### HR-SPEC-§4.2-01
> 하위 stage의 적법한 OOF 예측을 $\widehat\mu^{(s-1),\mathrm{OOF}}$라고 하면 신규 stage는:

상태: 실행 | hr/single.py walk

### HR-SPEC-§4.2-02
> $$
> e^{(s-1)}_{i,t,h}=y_{i,t,h}-\widehat\mu^{(s-1),\mathrm{OOF}}_{i,t,h}
> $$

상태: 실행 | hr/single.py walk

### HR-SPEC-§4.2-03
> $$
> \min_{\theta_s}\ \frac{\sum_{i,t,h}a_{i,t,h}
> [(e^{(s-1)}_{i,t,h}-f_{\theta_s,h}(X_{i,t}))/\sigma_h]^2}
> {\sum_{i,t,h}a_{i,t,h}}
> +\Omega_s(\theta_s).
> $$

상태: 실행 | MSE 기본, Huber 보조(H0|huber, H2|huber)

### HR-SPEC-§4.2-04
> a는 label maturity, 자산/시계 weight, 선택적인 학습시점 감쇠를 포함. sigma_h는 train robust target scale. 기본 MSE, Huber는 보조. OOF residual 생성 자체도 당시 train/selection/calibration이 past-only여야 한다. 한 train set에서 fitted residual을 생성하고 이를 OOF로 표기하지 않는다. 적합된 lower-stage는 teacher가 아니며 학습에 사용하는 target은 실제 y의 오차다. 별도 교사 모델로 추정된 soft target을 학습하거나 teacher의 representation을 모사하지 않는다.

상태: 실행 | hr/single.py walk

### HR-SPEC-§4.2-05
> 절차: 이전 stage를 각 inner expanding subfold에서 fit하고 OOF 예측 저장 → 해당 OOF residual로 신규 stage fit → 그 신규 stage를 평가하기 위해 전체 pipeline을 더 뒤쪽 inner validation origin에서 재수행 → 별도 calibration fold에서 lambda → outer test 예측. OOF origin 부족 시 warm-up 제외를 사전 고정. OOF base와 최종 재적합 base 간 분포 차이를 raw stage residual/feature scale에서 진단한다. 최종 base가 재적합됐다고 해서 test에서 새 branch calibration을 조정하지 않는다.

상태: 실행 | 단계마다 표본외 예측의 잔차로 학습. 재적합한 하위 단계 잔차와의 차이는 residual_shift.csv, 준비 기간을 뺀 비교는 H1|warmup, H2|warmup


## §4.3

### HR-SPEC-§4.3-01
> 기존 확정 예측 b의 OOF 오차 e=y−b와 신규 correction d에 대해:

상태: 실행 | hr/core.py serve

### HR-SPEC-§4.3-02
> $$
> \lambda^\star_h=\arg\min_{0\le\lambda\le1}\sum_j (e_{j,h}-\lambda d_{j,h})^2+\eta_h\lambda^2
> =\operatorname{clip}_{[0,1]}\frac{\sum_j e_{j,h}d_{j,h}}{\sum_j d_{j,h}^2+\eta_h}.
> $$

상태: 실행 | hr/core.py serve

### HR-SPEC-§4.3-03
> eta>=0, target scale에 정합된 OOF penalty. 임의로 각 fold에서 1을 선택하지 않는다. 첫 후보에는 계수 pooling(최근 3개 이상의 적법 OOF 구간), fixed eta 그리드 최소화, lambda=0을 포함. 시계마다 별도 계수. 60/120일의 성적 불확실성을 반영해 증거 부족 시 correction=0. 선택적으로 paired block bootstrap으로 $\operatorname{E}[ed]$의 하한이 0을 넘는 경우만 활성화하는 보수 대조군을 검토; 이는 약신호까지 삭제할 수 있는 heuristic이며 미래 성능을 보장하지 않는다. 인접 데이터에 같은 correction이 반복되므로 naive iid SE 사용 금지.

상태: 실행 | eta=0, h·E[d²], 고정 후보 가운데 보류 구간 오차 최소(etagrid), lambda=0, 부트스트랩 하한(guard)

### HR-SPEC-§4.3-04
> $$
> \Delta R(\lambda)=R(\lambda)-R(0)=\lambda^2\mathbb E[d^2]-2\lambda\mathbb E[ed].
> $$

상태: 실행 | hr/core.py serve

### HR-SPEC-§4.3-05
> Raw correction variance, $\operatorname{Corr}(e,d)$, $\mathbb E[ed]$, slope, activated fraction, MSE contribution without/with calibration, 그리고 stage가 0으로 돌아간 날짜를 기록. R1-희소의 100% fallback이 penalty에서 발생했는지 shrink에서 발생했는지 구분. 120일의 6% active date 손실 기여를 날짜별 진단.

상태: 실행 | metrics.csv(var_d, e_d, corr_e_d, slope_e_d, active), manifest.json(구간별 lambda), hr_chin_d0(원인 구분, 120일 날짜별)


## §5.1

### HR-SPEC-§5.1-01
> 초기 R0 입력과 동일한 direct features 및 4/8차 lag basis를 사용. 대표 채널 $x$에 대해:

상태: 실행 | 4구간 기저가 기본, 8구간 기저는 H4-basis와 R1에서 비교

### HR-SPEC-§5.1-02
> $$
> u_{i,t,j,r}=\frac{\sum_{\ell=0}^{L-1}B_{\ell r}M_{i,t-\ell,j}x_{i,t-\ell,j}}
> {\epsilon+\sum_{\ell=0}^{L-1}|B_{\ell r}|M_{i,t-\ell,j}}.
> $$

상태: 실행 | hr/features.py

### HR-SPEC-§5.1-03
> train에서 basis 출력 표준화, exact 1/5/20일 수익률 shortcut 보존. 비중첩 lag window의 대표 평균과 알려진 planted signal projection을 검사. 값/마스크/age를 혼합하더라도 missing과 실제 0을 구분. 단순 time weighted multiplication은 가격변화의 수치 자체를 왜곡할 수 있어 초기 사용 안 함.

상태: 실행 | hr/features.py


## §5.2

### HR-SPEC-§5.2-01
> $$
> I_{jk,t}^{(0)}=\gamma_{jk}u_{j,t}u_{k,t},\qquad
> c_t^{(0)}=\sum_{(j,k)\in\mathcal E}I_{jk,t}^{(0)}.
> $$

상태: 실행 | hr/features.py pair, hr/solvers.py

### HR-SPEC-§5.2-02
> u는 각 변수 그룹의 대표 표준화 scalar. pair product는 train mean/scale로 재표준화하고 coefficient 크기를 정규화. 서로 다른 scale 및 mask/age는 static explicit probe에서 통제. 처음에는 사전 정의 10~20 pair(related equity × FX, ETF × volatility, target trend × market regime 등), 그다음 위계적으로 늘린다. 33개 그룹의 가능한 undirected pair는 528개. 무제한 검색을 하지 않는다. Pair 선택은 train only로 수행하며 비교 대상의 입력 정보량을 맞춘다.

상태: 실행 | hr/features.py pair, hr/solvers.py

### HR-SPEC-§5.2-03
> $$
> \Omega_C(\gamma)=\rho_C\|\gamma\|_2^2
> $$

상태: 실행 | hr/features.py pair, hr/solvers.py

### HR-SPEC-§5.2-04
> Ridge 기본, Elastic Net과 Group Lasso 비교. 약한 신호가 여러 변수에 분산된 경우 강제 sparsity가 signal을 함께 제거할 수 있음. 복잡도는 batch B, pair q에서 O(Bq) multiply 및 sum; lag rank 확장은 O(BqR) 이상. GPU 없이도 static linear/pair 진단은 가능.

상태: 실행 | hr/features.py pair, hr/solvers.py


## §5.3

### HR-SPEC-§5.3-01
> $$
> I_{jk,t}^{(1)}=\sum_{r=1}^{R_q}w_{jk,r}
> (v_{j,r}^\top u_{j,t})(v_{k,r}^\top u_{k,t}).
> $$

상태: 조건 미충족으로 보류 | 코드와 합성시험까지 실행(H4, H4-basis, H4-rank, H5, H5-gate). 실제 자료는 보류

### HR-SPEC-§5.3-02
> 먼저 고정 명시 lag dyad를 사용하고 학습 투영은 정적 성공 이후. R_q=2/4 시작.

상태: 조건 미충족으로 보류 | 코드와 합성시험까지 실행(H4, H4-basis, H4-rank, H5, H5-gate). 실제 자료는 보류

### HR-SPEC-§5.3-03
> $$
> a_{j,t}(u_j,c)=a_j(u_j)+\sum_{k=1}^{Q}\delta_{jk}u_j c_k.
> $$

상태: 조건 미충족으로 보류 | 코드와 합성시험까지 실행(H4, H4-basis, H4-rank, H5, H5-gate). 실제 자료는 보류

### HR-SPEC-§5.3-04
> 상황에 따라 부호가 바뀌는 main signal을 explicit regime×main product로 테스트한다. c는 당시 알려진 시장 변동성/환율 변화 등 저차 context; 명시된 interaction 측면에서도 해석 가능. Contextual gate $\tanh(g_{jk}(c_t))I_{jk}^{(1)}$는 그 뒤에만 추가. Gate×weight의 scale/sign 비식별성 존재. 강한 heredity(주효과가 반드시 존재해야 pair 허용)를 강제하면 pure interaction을 삭제할 수 있으므로 비교 대상으로만 두고 필수화하지 않는다.

상태: 조건 미충족으로 보류 | 합성시험 실행(중심화한 국면 신호 regime_centered 포함). 강한 heredity는 H2-hered로 비교


## §5.4

### HR-SPEC-§5.4-01
> $$
> \hat\mu=m+\lambda_L\ell+\lambda_N\sum_j a_j+
> \lambda_C\sum_{(j,k)\in\mathcal E}I_{jk}.
> $$

상태: 실행 | hr/evaluate.py ledger

### HR-SPEC-§5.4-02
> 각 예측에 해당 ledger의 항을 저장하고 총합 검증(tolerance). Correlated features에서는 main/pair 배분이 고유하거나 인과적이지 않다. 동적 context에 다른 변수가 들어가면 implicit 고차 상호작용을 포함한다. 필요 시 train reference distribution으로 lower-order projection 제거를 비교(OOF transform, test에서 다시 fit 금지). 전체 forward를 재계산한 perturbation sensitivity 및 fold/seed stability도 보고. Attention weight나 gate 값 자체를 SHAP 또는 인과효과라 하지 않는다.

상태: 실행 | 날짜별 항 저장(artifacts/ledger_daily.parquet)과 합 검증, purify, 부호 안정성, 전체 재계산 섭동(perturbation.csv). 시드 간 안정성은 시드 1개라 재지 못함


## §6.1

### HR-SPEC-§6.1-01
> 고정 config 진단은 보고서에서 앞선 안정 설정으로 이미 일부 dev를 본 것이므로 causal diagnosis only. 먼저 동일 origin 범위, seed, target, input group 및 훈련 예산에서 fixed vs 10-candidate selection을 비교한다. Model family마다 trial budget 동일, tuning search space를 2~3개의 핵심 축(regularization, width, rank)으로 제한. 초기 search에서는 input length/feature group/attention depth 동시 변경 금지. 복수 구간을 이용할 때 각 past validation fold는 현재 outer date 기준 완료된 label만 사용.

상태: 실행 | R1: hr/r1_selection.py(D1·D2). HR: 규칙 다섯 가지 비교

### HR-SPEC-§6.1-02
> Normalized MSE ratio:

상태: 실행 | hr/core.py select

### HR-SPEC-§6.1-03
> $$
> q_{k,h}(\theta)=\frac{\sum_{t\in V_k}(y_{t,h}-\hat\mu_{t,h}(\theta))^2}
> {\sum_{t\in V_k}(y_{t,h}-m_{t,h})^2},\quad
> J_h(\theta)=\overline q_h(\theta)+\alpha\,\widehat{\operatorname{SE}}_{\rm block}(\overline q_h(\theta)).
> $$

상태: 실행 | hr/core.py select

### HR-SPEC-§6.1-04
> 초기 $\alpha=0/1$ 고정 비교, 최소 3개 적법 과거 OOF validation block부터(장기 h는 더 긴 block 필요). q의 fold 평균·pooled ratio 가중 방식은 사전에 정의. 불확실성이 큰 후보의 선택을 줄이는 penalty는 heuristic; tuning 절차 전체의 OOS 성능으로 판단. One-standard-error 대안: best와 paired loss 차이가 불확실성 범위 안인 후보 가운데 parameter count, rank, pair count, latency, config ID 순서의 사전 복잡도 기준으로 가장 단순한 후보 선택. 복수 모델의 검증 성과를 보며 alpha를 다시 최적화하지 않는다.

상태: 실행 | hr/core.py select


## §6.2

### HR-SPEC-§6.2-01
> Outer 17 dev windows 재현(개발 자료임).

상태: 실행 | hr/core.py serve

### HR-SPEC-§6.2-02
> 1. Train: 해당 cutoff에 matured labels만 포함.

상태: 실행 | hr/core.py serve

### HR-SPEC-§6.2-03
> 2. Inner chronological blocks: hyperparam selection & early stopping. 각 boundary에서 label_end 기준 purge. 동일 시점 전 자산을 같은 split에 둠.

상태: 실행 | purge 적용. 추가 embargo 민감도(필요시)는 하지 않음

### HR-SPEC-§6.2-04
> 3. 별도 chronological OOF calibration: 선택한 pipeline으로 forecast하고 lambda 추정. Selection과 calibration의 target label overlap purge; 필요시 additional embargo sensitivity.

상태: 실행 | purge 적용. 추가 embargo 민감도(필요시)는 하지 않음

### HR-SPEC-§6.2-05
> 4. Outer next block: config, data/fit rule, refresh frequency 고정 상태로 예측.

상태: 실행 | hr/core.py serve

### HR-SPEC-§6.2-06
> 5. Frozen selection rule 이후 locked test(2024-12-19 onward) 한 번. 사전 고정한 periodic refit은 허용하나 architecture, config search 규칙, thresholds, feature list 변경 금지.

상태: 보류 | 확정된 모델이 없어 잠금 구간을 열지 않음

### HR-SPEC-§6.2-07
> h=60/120은 1년 validation에 적법한 비중첩 타깃 약 3/1개로 보고됨. 3개 validation block의 평균도 자동 해결이 아니다. 대조안은 더 긴 validation 또는 고정 simple hyperparams, horizon-specific fallback. 실제 2024-12-19 이후 데이터도 label maturity를 충족한 것만 포함한다.

상태: 실행 | hr/core.py serve


## §7

### HR-SPEC-§7-01
> 단일 삼성전자 목표에서 여러 상장 주식 및 ETF를 target으로 학습해 공유 금융 패턴을 추정. 모든 종목의 시점별 데이터를 쌓는 것과 독립 표본 수가 같은 비율로 증가하는 것은 다르다. 공통 시장 충격, 업종 correlation, 동일 target horizon 중첩이 남는다.

상태: 실행 | 주식(P0-S~P1-H3)과 한국 ETF 14종(+ETF). ETF는 지금 남아 있는 종목뿐이라 민감도로만 봄


## §7.1

### HR-SPEC-§7.1-01
> $$
> \hat\mu_{i,t,h}
> =m_{i,t,h}
> +\lambda_{L,h}(\beta_h^\top z_{i,t}+b_{i,h}^\top z_{i,t})
> +\lambda_{N,h}n_{\theta_N,h}(X_{i,t},e_i)
> +\lambda_{C,h}c_{\theta_C,h}(X_{i,t},e_i).
> $$

상태: 실행 | P0-B(선형), P0-N(비선형 주효과), P1·P1-H3(쌍)

### HR-SPEC-§7.1-02
> $\beta_h$는 공통 계수, $b_{i,h}$는 작은 종목별 편차로 초기에는 $\rho_b\sum_i\|b_i\|^2$ penalty 또는 hierarchical Gaussian prior. $e_i$는 업종/거래소 등 time-valid metadata, 이후 작은 4/8차 asset embedding 고려. 적은 이력의 종목은 shared path에 의존. 미관측 종목 transfer는 metadata/shared path로만 평가(unknown embedding policy). 초기 pooled Ridge → partial pool Ridge → explicit CHIN 순. attention이나 큰 asset embedding이 최초 단계의 필요조건은 아니다.

상태: 실행 | 종목 임베딩은 후속 항목이라 쓰지 않음. e_i는 그해 시작 전에 정해진 거래대금 순위

### HR-SPEC-§7.1-03
> $$
> \mathcal L_h=\frac1{|\mathcal T|}
> \sum_{t\in\mathcal T}\frac1{|\mathcal A_t|}
> \sum_{i\in\mathcal A_t}\left(\frac{y_{i,t,h}-\hat\mu_{i,t,h}}{\sigma_{i,h}}\right)^2
> +\rho_b\sum_i\|b_{i,h}\|^2+\Omega.
> $$

상태: 실행 | hr/panel.py

### HR-SPEC-§7.1-04
> 동일 날짜마다 available/matured assets의 평균 loss를 집계해 종목이 많은 날짜가 과대 가중되지 않게 한다. sigma는 train-only robust scale. 극저변동/신생 종목 scale floor를 정해 과대 weighting 방지. 동일 시계 목표를 별도로 평가; Samsung target OOS와 전체 panel OOS를 각각 보고, panel 평균이 삼성전자의 약화를 숨기면 안 됨.

상태: 실행 | hr/panel.py


## §7.2

### HR-SPEC-§7.2-01
> - 1차 패널 20~50개부터(반도체/IT 또는 한국 주식·ETF, 확보 가능 여부 확인). 100개 등 확장은 전 asset 동일 기준 품질 검사 후.

상태: 실행 | 20·50종목, ETF 14종 추가판. 100종목 확장은 하지 않음(원문은 품질 검사 뒤의 확장)

### HR-SPEC-§7.2-02
> - target asset i의 own-return feature와 관련 기업 feature의 역할을 공통 schema로 mapping (시장, 업종, peer basket 등). 종목 j가 target일 때 미래 종가가 다른 asset i의 feature에 들어가지 않게 실제 timestamp 기준 universe-wide cutoff.

상태: 실행 | hr/panel.py, hr/panel_report.py

### HR-SPEC-§7.2-03
> - 현재 생존 종목만 과거 전체 기간에 넣지 않음. Point-in-time 상장/상폐, index/industry membership, 기업행사, 과거 liquidity, 환율·거래일 달력 관리. Delisting return 확보 불가 시 명시와 민감도.

상태: 실행 | 상장폐지 종목 포함. 폐지로 끝나지 않은 레이블은 마지막 거래일까지의 수익률로 채움. 거래정지 뒤 폐지된 종목은 정지 이후 손실이 빠짐. 업종 코드는 현재 기준이라 입력에 쓰지 않음

### HR-SPEC-§7.2-04
> - time split은 **전 asset 동시 분할**. 각 종목 calendar label_end_ts 기준 purge. 같은 날짜를 train과 test에 다른 자산으로 분리하지 않음. asset holdout은 추가 cross-asset transfer 실험; 실제 미래 시간 holdout을 대체하지 않는다.

상태: 실행 | hr/panel.py, hr/panel_report.py

### HR-SPEC-§7.2-05
> - baseline: 단일 R0, pooled Ridge, partial pool Ridge, panel static CHIN, 선택 panel contextual. 동일 자산 universe, 원천 features, 예측 dates.

상태: 실행 | 선택 항목인 panel contextual은 실행 안 함

### HR-SPEC-§7.2-06
> - panel 확대 효과는 종목 수 증가 vs 총 훈련 step/학습 시간 증가 confounding이 있으므로 시간/step-matched 대조. 샘플 batch는 날짜/asset 균형.

상태: 실행 | P0-M: 하루 한 종목만 뽑아 학습 행 수를 맞춤

### HR-SPEC-§7.2-07
> - uncertainty: asset별 성과와 date-level loss differential 집계, 모든 자산을 같은 date block으로 resampling(동시 시장 충격 보존). 특정 업종 및 기간 exclusion은 robustness only.

상태: 실행 | hr/panel.py, hr/panel_report.py

### HR-SPEC-§7.2-08
> - 데이터는 많아져도 미래 국면 종류가 늘지 않을 수 있음. 판별 가능한 weak signal 존재는 실험으로 확인해야 한다.

상태: 실행 | hr/panel.py, hr/panel_report.py


## §8

### HR-SPEC-§8-01
> 입력 lookback weighting과 **훈련 origin weighting**은 구분한다. 현재는 input decay 및 multi-scale 구조를 미리 변경하지 않는다. R0 및 static CHIN이 안정적으로 작동한 뒤 train recency만 변경한다.

상태: 실행 | hr/core.py decay_weights, W0

### HR-SPEC-§8-02
> $$
> w_{t,s}=2^{-\Delta(t,s)/\tau},\quad
> \mathcal L_t=\frac{\sum_{s\in\mathcal I_t}w_{t,s}\mathcal L_s}{\sum_s w_{t,s}}+\Omega(\theta).
> $$

상태: 실행 | hr/core.py decay_weights, W0

### HR-SPEC-§8-03
> Delta는 거래일 경과. A: expanding uniform, B: 약 5년(1,250거래일), C: 약 3년(750거래일), D: rolling 5년. 값은 가설. 단일 종목 및 panel에서 같은 origins 평가. Shrink calibration에 recency를 적용할지 여부도 사전 고정. 강한 감쇠는 추정 분산 증가; weight만의 Kish ESS $(\sum w)^2/\sum w^2$는 독립 관측을 가정한 weighting 진단일 뿐 시계열 유효표본은 아니다. 장기 시계는 별도 대응. 이후 attention logit에 time bias와 multi-scale lag를 시험할 경우 앞서 RA-TCHIN 설계대로 한 축씩 추가.

상태: 실행 | 단일 종목 H0·H2, 다종목 P0-A·P0-B. Kish ESS는 kish.csv


## §9.1

### HR-SPEC-§9.1-01
> 실제 X의 시계열 correlation, missingness, market alignment를 보존하고 train-only scale로 planted function S를 표준화. Synthetic signal에 직접 미래 값이 들어가지 않도록 검사.

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-02
> $$
> Y^{\rm syn}_{i,t}=\sqrt{\rho}S(X_{i,t})+\sqrt{1-\rho}\epsilon_{i,t},
> \quad \rho\in\{0,0.01,0.03,0.10\}.
> $$

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-03
> $\epsilon$은 초기 iid Gaussian, robustness로 fat-tailed/volatility-dependent noise와 panel common shock 추가. rho는 생성 가정의 nominal population R². Train origin, validation, outer test에 동일 DGP 정의 및 independent seed 적용; 실제 finite-window SNR은 실측 기록. 시뮬레이터는 실제 y와 분리.

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-04
> | DGP | S 예시 | 목적 |

상태: 전제 | 표 머리글

### HR-SPEC-§9.1-05
> | Null | 0; rho=0 | 가짜 신호 및 잘못된 selection |

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-06
> | Linear | exact recent-5d target return | direct feature 복구 |

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-07
> | Cross-pair | standardized NVDA lag × FX lag | 정적 interaction |

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-08
> | Regime sign | target trend × centered observed volatility regime | conditional main |

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-09
> | Nonlinear lag | nonlinear function of known lag/stat | lag basis 및 비선형 |

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-10
> | Incremental | linear signal + weak known pair | R0 보존·추가 신호 |

상태: 실행 | hr/synthetic.py

### HR-SPEC-§9.1-11
> | Optional panel | common S + asset-specific deviation | partial pooling |

상태: 실행 | hr/panel.py --synthetic

### HR-SPEC-§9.1-12
> | Optional null-after-linear | only linear signal; no pair | 불필요 correction 억제 |

상태: 실행 | linear5에서 H2의 보정 크기로 확인

### HR-SPEC-§9.1-13
> Oracle: 진짜 S를 알고 있는 평가 전용 benchmark. Direct planted feature ridge에는 정답 함수의 feature를 투입하되 관측 synthetic target으로 계수 학습; oracle 출력/representation을 HR-CHIN에 전달하지 않는다. Direct planted-feature Ridge vs basis Ridge vs explicit pair vs gated CHIN으로 표현/추정 분리. Basis projection R²와 exact-feature extraction consistency 측정.

상태: 실행 | direct·basis ridge, hr/representation.py


## §9.2

### HR-SPEC-§9.2-01
> $$
> \mathrm{Recovery}(\%)=100\cdot R^2_{\rm model,OOS}/R^2_{\rm oracle,OOS}.
> $$

상태: 실행 | hr/synthetic.py judge

### HR-SPEC-§9.2-02
> 기존 보고서 정의와 일치하는지 재현 시 검증. 동일 baseline, dates, denominator. Oracle OOS R²가 0 이하 또는 매우 작으면 회수율 불안정/정의불가로 표시하고 raw MSE, known-signal estimation error를 사용. Null에서는 회수율 계산하지 않고 OOS R², best-validation inflation, false activation rate, correction amplitude, MSE gap 보고. Incremental DGP는 R0 대비 추가 loss 감소 및 linear-only 복귀도 기록.

상태: 실행 | hr/synthetic.py judge

### HR-SPEC-§9.2-03
> Seed 최소 8개 권장(연산 부족 시 4개 사전 고정 후 확대), 5개 chronological window, dataset/noise/init seeds 분리하고 모든 모델 동일 seed. 기존 five-window와 동일한 origin set 사용. Fixed vs robust selection을 nested 비교. 3% 신호 회수율 중앙값 50%는 초기 heuristic gate; DGP별 실패/분산도 보고해 한 쉬운 linear DGP가 어려운 interaction 실패를 감추지 않게 한다. Null raw 및 calibrated R²/activation도 함께 검토. 통과가 실제 수익률 우위를 보장하지 않으며 실패 시 구조 확대를 보류.

상태: 변경 | 시드 1개. DEVIATIONS.md


## §10

### HR-SPEC-§10-01
> | ID | 실험 | 목적 / 채택 조건 |

상태: 전제 | 표 머리글

### HR-SPEC-§10-02
> | D0 | 기존 결과 동일 dates/groups/seed 재현 | 누수 수정, scoring, baseline 및 λ 검증 |

상태: 실행 | hr_chin_d0

### HR-SPEC-§10-03
> | D1 | fixed-config vs original 10-candidate selection | 선택 효과 단독 분리 |

상태: 실행 | hr_chin_r1_selection

### HR-SPEC-§10-04
> | D2 | multi-window robust selection | null inflation 감소 / planted recovery |

상태: 실행 | hr_chin_r1_selection, hr_chin_synthetic

### HR-SPEC-§10-05
> | H0 | R0 Ridge/EN, locked path | 1일 positive R² 재현 |

상태: 실행 | H0(새 고르기 규칙)과 R0-locked(기존 절차 그대로)

### HR-SPEC-§10-06
> | H1 | H0 + nonlinear additive main | 추가 가치 |

상태: 실행 | H1, H1-nn, R0+H1

### HR-SPEC-§10-07
> | H2 | H0 + static explicit pair | 상호작용-only 포함 |

상태: 실행 | H2, H2-enet, H2-glasso, H2-hered, pair-only, R0+H2

### HR-SPEC-§10-08
> | H3 | H1 + static pair | 계층별 추가 가치 |

상태: 실행 | H3, R0+H1+H3

### HR-SPEC-§10-09
> | H4 | H2/H3 + lag/rank | lag 추가 가치 |

상태: 조건 미충족으로 보류 | 합성시험만

### HR-SPEC-§10-10
> | H5 | H4 + regime interaction | context 값 |

상태: 조건 미충족으로 보류 | 합성시험만

### HR-SPEC-§10-11
> | P0 | pooled/partial-pool Ridge | panel 효과와 선형 baseline |

상태: 실행 | P0-S, P0-A, P0-M, P0-B

### HR-SPEC-§10-12
> | P1 | panel static CHIN (H2/H3) | cross-asset interaction |

상태: 실행 | P1, P1-H3

### HR-SPEC-§10-13
> | W0 | uniform vs smooth decay vs rolling | drift 대응 |

상태: 실행 | H0|half5y 등

### HR-SPEC-§10-14
> | A1 | temporal/variable axial attention | H4/H5의 성능 증거 이후 |

상태: 조건 미충족으로 보류

### HR-SPEC-§10-15
> | A2 | K=2/3 tied vs untied / multi-scale | A1 추가 가치 이후 |

상태: 조건 미충족으로 보류

### HR-SPEC-§10-16
> 논문 방식 R1(33 groups)은 D2 및 합성시험 통과 후 실제 평가해 비교. 동일 22/33 지원 여부 해결 전에는 model family 차이 주장 금지. Results sheet에 model ID/config hash/seed/horizon/split/fit_time/parameter count/OOF raw + calibrated 기록. R1 통과 및 R0 대비 개선 없는 상태에서 R2/loop 실행 보류.

상태: 조건 미충족으로 보류 | R1이 합성시험에 미달해 실제 자료 실행 안 함

### HR-SPEC-§10-17
> **판정 및 순서:** D0→D1→D2→H0/H2(+H1)→H3/H4. 병행 가능하면 panel 데이터 품질 준비와 P0부터. H0 대비 추가적 pair 예측력이 없으면 H0 유지; 합성만 통과해도 실제 외부성능 없으면 채택하지 않는다. 60/120일은 exploratory 별도 보고, 안정적 공통 근거 없이 1일 모델 실패를 장기 모델 성능으로 상쇄하지 않는다. 처음부터 40일 추가 또는 광범위한 lookback sweep은 금지.

상태: 실행


## §11.1

### HR-SPEC-§11.1-01
> $$
> R^2_{{\rm OOS},h}=1-\frac{\sum_t(y_{t,h}-\hat\mu_{t,h})^2}{\sum_t(y_{t,h}-m_{t,h})^2},
> \quad
> R^2_{{\rm add},h}=1-\frac{\sum_t(y_{t,h}-\hat\mu_{t,h})^2}
> {\sum_t(y_{t,h}-\hat\mu^{\rm prev}_{t,h})^2}.
> $$

상태: 실행 | hr/evaluate.py

### HR-SPEC-§11.1-02
> - 1일 primary, 5/20일 secondary(사전 정한 multiplicity adjustment/탐색 구분). 60/120일 exploratory. R0의 14/17 우위는 의존된 paired 결과이지 독립 binomial 성과 아님.

상태: 실행 | Holm 보정은 역할(primary, secondary, exploratory)별

### HR-SPEC-§11.1-03
> - 동일 origin의 paired squared loss differential, pooled OOS R²/MSE ratio, raw/final slope, correlation, RMSE, MAE, activation rate 및 worst fold. 표본외 loss에 대한 HAC 또는 moving-block bootstrap. 시계별 h 이상 시작 block 및 sensitivity, 매우 긴 h에서는 추론 불확실성 강조. Nested comparison은 Clark-West 보조(가정 충족 시), adjusted 통계가 실현 MSE 개선을 대신하지 않는다.

상태: 실행 | hr/evaluate.py

### HR-SPEC-§11.1-04
> - 모든 17 windows 포함 primary. 2008 등 위기 제외와 국면 분리는 robustness. Selection, calibration, scoring 날짜 일치 및 scaler audit.

상태: 실행 | hr/evaluate.py

### HR-SPEC-§11.1-05
> - 보고서의 R0 trading 무비용 1억6,423만 / 0.15% 비용 1,885만 / 보유 7,253만. 다른 R1 보유 7,274만은 평가 종료일/표본 차이 확인 필요. 거래비용 0.15%가 per-side인지 round trip인지 정의, 동일 주문·체결 가능 시점, 가격/배당/거래비용·슬리피지 포함.

상태: 실행 | hr/evaluate.py

### HR-SPEC-§11.1-06
> - 통계 예측 성능과 경제적 리스크/순수익은 별개. Turnover, after-cost PnL, drawdown, buy-and-hold benchmark, exposure, signal threshold 사전 지정. 거래 규칙 튜닝도 inner only. 수익률 예측에 대한 수학적 연구이며 매매 성과를 보장하지 않음.

상태: 실행 | hr/evaluate.py

### HR-SPEC-§11.1-07
> - Optional Student-t/scale model은 mean 선발 후 독립적으로 적합. uncertainty interval, coverage, CRPS/NLL, VaR breach는 별도. GARCH를 독립 scale estimator/benchmark로만 선택 사용 가능; teacher 아님.

상태: 조건 미충족으로 보류 | 채택된 평균 모델이 없음


## §11.2

### HR-SPEC-§11.2-01
> RTX 4070 Ti 12GB. 최초 Ridge, explicit pair는 CPU 우선; 작은 nonlinear head width 4/8, rank 2/4, pair 10/20, dropout 0~0.1, AdamW 3e-4~1e-3, batch 32/64/128, early stopping은 paired synthetic 진단과 같이 확인. 수치는 시작점이며 실측 아님. 동일 model trials, peak VRAM/CPU memory, epoch 및 full nested wall-clock, batch1 latency p50/p95, daily refresh, failures 측정. Panel work는 parquet 및 lazy/grouped loading, market macro feature cache, 날짜 grouped sampling으로 관리. 동일 날짜·asset feature 재계산 금지. GPU/CPU별 실제 profiler.

상태: 실행 | resources.csv, latency.csv(p50·p95), manifest.json(최대 메모리, 신경망 epoch·GPU 메모리)

### HR-SPEC-§11.2-02
> 모듈(권장): data/pit, data/universe, features/lag, features/interaction, models/baselines, models/hierarchical, models/panel, selection/chronological, calibration/oof, experiments/synthetic, evaluation/paired, serving/fallback. Artifact registry에 input_schema/scaler/basis/pair list/model/config/shrink/fold cutoff/feature availability hash 저장. 기존 repo 파일 경로는 report의 experiments/ra_tchin_g22, experiments/ra_tchin_codex_inner_preprocessing, experiments/ra_tchin_v4_synthetic 및 docs/research/s0/ra_tchin_results.md를 참조. 신규 artifacts는 hr_chin prefix. 이전 파일이나 결과를 덮어쓰지 않는다.

상태: 실행 | 모듈 이름 대응은 hr/__init__.py. registry는 H0~H3의 1일 모델


## §11.3

### HR-SPEC-§11.3-01
> 아래 NumPy 구현은 static pair diagnostic 및 단일 branch shrink 예시이며 전체 모델/backtest가 아니다. 입력 u는 train에서만 표준화된 [n,p], pair_idx는 사전 지정 또는 train에서만 선택한 [q,2]. 전체 시계열 splitting 및 inner scaling은 별도 pipeline에서 담당.

상태: 전제

### HR-SPEC-§11.3-02
> ~~~python
> from __future__ import annotations
> import numpy as np
> from numpy.typing import NDArray
>
> Float = NDArray[np.float64]
> Int = NDArray[np.int64]
>
> def pair_features(u: Float, pairs: Int) -> Float:
>     """Explicit signed-product basis, O(n*q); input is PIT fit-transformed."""
>     if u.ndim != 2 or pairs.ndim != 2 or pairs.shape[1] != 2:
>         raise ValueError("Expected u=[n,p], pairs=[q,2]")
>     if np.any(pairs < 0) or np.any(pairs >= u.shape[1]):
>         raise ValueError("Pair column index out of range")
>     return u[:, pairs[:, 0]] * u[:, pairs[:, 1]]
>
> def ridge_fit(x: Float, target: Float, alpha: float) -> Float:
>     """Small diagnostic; centered features and target; alpha > 0."""
>     if x.ndim != 2 or target.shape != (x.shape[0],) or alpha <= 0:
>         raise ValueError("Invalid shape or ridge penalty")
>     # Augmented least squares is numerically preferable to explicit inverse.
>     p = x.shape[1]
>     return np.linalg.lstsq(
>         np.vstack((x, np.sqrt(alpha) * np.eye(p))),
>         np.concatenate((target, np.zeros(p))), rcond=None
>     )[0]
>
> def fit_incremental_shrinkage(error: Float, correction: Float,
>                               eta: float = 0.0) -> float:
>     """Fit on an honest past calibration fold, never outer test."""
>     if error.ndim != 1 or error.shape != correction.shape or eta < 0:
>         raise ValueError("Invalid calibration shape or penalty")
>     keep = np.isfinite(error) & np.isfinite(correction)
>     e, d = error[keep], correction[keep]
>     denom = float(d @ d) + eta
>     return float(np.clip((e @ d) / denom, 0., 1.)) if denom > 0 else 0.
> ~~~

상태: 실행 | 같은 식을 hr/core.py shrinkage, hr/solvers.py, hr/features.py에 구현

### HR-SPEC-§11.3-03
> Feature centering, target intercept 및 inverse transform은 train scaler로 관리. Sparse matrix/iterative solver는 큰 문제에서 별도 적용. Actual model pipeline과 단위 테스트: future mutation invariance, asset time-split leakage, exact lag projection, empty OOF, shrink=0 fallback exact equality, correction ledger sum, sign reversal synthetic, seed deterministic, group support, same-origin evaluation. 이 예제는 수학적 핵심 진단용이며 전체 모델 학습 및 실데이터 실험은 아직 실행하지 않았다.

상태: 실행 | tests/unit/tchin/test_hr_chin.py


## §12

### HR-SPEC-§12-01
> - [ ] R0 및 R1-희소 재현, 22/33 group과 원본 dates/cutoff 확인.

상태: 실행

### HR-SPEC-§12-02
> - [ ] 동일 조건 fixed vs selected, raw vs calibrated 신호 보존 분석.

상태: 실행

### HR-SPEC-§12-03
> - [ ] 3% synthetic 회수율 50% heuristic gate, 각 DGP 및 null 결과 공개.

상태: 실행

### HR-SPEC-§12-04
> - [ ] 여러 seed, 같은 outer dates, nested selection/calibration purge.

상태: 변경 | 시드 1개. 나머지는 실행

### HR-SPEC-§12-05
> - [ ] R0를 보존하는 fallback 정확 일치. 새로운 branch의 성능 부재 시 삭제.

상태: 실행

### HR-SPEC-§12-06
> - [ ] 1일 primary OOS accuracy, R0 대비 pair incremental 성과, uncertainty.

상태: 실행

### HR-SPEC-§12-07
> - [ ] 패널의 시점별 universe 및 동시 split 검증; Samsung-specific panel 평가.

상태: 실행

### HR-SPEC-§12-08
> - [ ] attention/loop는 선행 성능 개선 후에만; pure teacher-free.

상태: 조건 미충족으로 보류

### HR-SPEC-§12-09
> - [ ] 2024-12-19 이후 최종 잠금 테스트는 신규 profile/gate가 frozen된 후 한 번.

상태: 보류 | 확정된 모델이 없음

### HR-SPEC-§12-10
> - [ ] 실측 운영 비용 및 거래비용을 별도 보고.

상태: 실행

### HR-SPEC-§12-11
> - [ ] 개선 미확인 시 baseline 유지하고 실패 원인/신뢰구간 그대로 보고.

상태: 실행

### HR-SPEC-§12-12
> **중단 원칙:** 모델을 복잡하게 만드는 데 성공하는 것이 아니라, 신호 존재를 판단하고 실제로 더 맞추는 것이 성공 기준. Robust selection 및 정적 상호작용에서도 합성검증 불통과면 feature/DGP/데이터 개선을 먼저 한다. 단일 종목 학습에 명백한 한계가 있으면 P0 pooled baseline부터 검토. 실증된 추가 성능 없이 HR-CHIN을 최종 모델로 확정하지 않는다.

상태: 실행


## §13

### HR-SPEC-§13-01
> 본 논문의 novelty는 residual, ridge, sparse interaction 또는 panel learning 각각의 발명에 있지 않다. 금융 약신호 조건에서 계층적 잔차 보존, 합성 signal recovery, low-variance model selection, partial pooling의 검증을 결합한 설계 및 실증적 개선이 연구 기여 후보이다. 기존 모델과 동일 자원·데이터에서 비교하고 negative results를 숨기지 않는다.

상태: 전제

### HR-SPEC-§13-02
> 1. 내부 자료. RA-TCHIN 성능 원인 분석 보고서(2026-12-25); RA-TCHIN v2.1 개발/논문 초안(2026-12-24); T-CHIN 성능 원인 분석 및 초기 CHIN 연구 초안.

상태: 전제

### HR-SPEC-§13-03
> 2. Cawley, G. C., & Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. JMLR, 11, 2079–2107. https://jmlr.csail.mit.edu/papers/v11/cawley10a.html

상태: 전제

### HR-SPEC-§13-04
> 3. Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. Journal of Econometrics, 138(1), 291–311. https://doi.org/10.1016/j.jeconom.2006.05.023

상태: 전제

### HR-SPEC-§13-05
> 4. Valkanov, R. (2003). Long-horizon regressions: theoretical results and applications. Journal of Financial Economics. https://rady.ucsd.edu/_files/faculty-research/valkanov/long-horizon.pdf

상태: 전제

### HR-SPEC-§13-06
> 5. Campbell, J. Y., & Thompson, S. B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? Review of Financial Studies. https://doi.org/10.1093/rfs/hhm055

상태: 전제

### HR-SPEC-§13-07
> 6. Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. Review of Financial Studies. https://doi.org/10.1093/rfs/hhaa009

상태: 전제

### HR-SPEC-§13-08
> 7. Lengerich, B. et al. (2020). Purifying Interaction Effects with the Functional ANOVA: An Efficient Algorithm for Recovering Identifiable Additive Models. AISTATS. https://proceedings.mlr.press/v108/lengerich20a.html

상태: 전제

### HR-SPEC-§13-09
> 8. Zhang, Y., & Yan, J. (2023). Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting. ICLR. https://github.com/Thinklab-SJTU/Crossformer (후속 attention 대조)

상태: 전제

### HR-SPEC-§13-10
> **실행 권고:** 가장 먼저 동일 데이터에서 D0/D1/D2를 수행하고 R0 신호가 유지되는지 확인. R0 + 정적 CHIN의 추가 가치를 확인한 뒤 lag/context를 추가한다. 동시에 패널 데이터의 availability 및 universe를 준비하되 pooled Ridge부터 검증한다.

상태: 전제
