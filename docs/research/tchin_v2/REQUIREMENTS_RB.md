# RB-HR-CHIN v1.0 요구사항 목록 (REQUIREMENTS_RB)

명세의 문장·항목·표·수식을 원문 그대로 옮기고 처리 상태를 적은 목록이다. 원문과 다르면 원문이 우선한다.

- `RB-SPEC`: `RB-HR-CHIN_v1.0_개발및실험명세.md`
- `RB-PAPER`: `RB-HR-CHIN_v1.0_논문초안.pdf`. 명세보다 구체적으로 요구하는 항목만 맨 아래에 옮겼다.
- 상태: 전제(설명·인용), 실행(코드와 결과가 있음), 조건 미충족으로 보류(원문이 정한 조건을 만족하지 못함), 보류(후속·선택·권장 항목),
  변경(`DEVIATIONS.md`에 기록).
- 코드 경로는 `src/tchin/` 기준이다. 결과 파일은 `experiments/rb_hr_chin/`, 해석은 `docs/research/s0/rb_hr_chin_results.md`에 있다.


## §0

### RB-SPEC-§0-01
> **Relational Bayesian Hierarchical Residual CHIN (Teacher-Free)**  
> 2026-12-26 | HR-CHIN/RA-CHIN 후속 연구 후보 | 연구 설계 및 개발 지침

상태: 전제

### RB-SPEC-§0-02
> > 요약: 기존 모델을 폐기하지 않고 금융 변수 간 관계 자체를 설명변수로 표현하고, 서로 다른 시간 시차의 명시적 상호작용을 계층적으로 추정하며, 베이지안 축소로 작은 표본에서 발생하는 추정 분산을 제어한다. STDF-Net처럼 목표·세션 중심으로 별도 문제를 정의하는 독립 계열이 아니라 기존 CHIN 계열의 feature-first 확장이다. R0 선형 경로를 보존하며 성능을 최우선으로 한다. LightGBM 교사, 지식 증류, pseudo-label, 교사 예측/representation 모사는 사용하지 않는다. 본 문서의 새 구조와 수치는 연구 계획이며 RB-HR-CHIN의 실험 성과는 아직 없다.

상태: 전제 | 증류, pseudo-label, 교사 예측은 코드 어디에도 없다


## §1

### RB-SPEC-§1-01
> 출처: 내부 「모델링 진행 보고서」(S0, 2026-12-25), 「RA-TCHIN 성능 원인 분석 보고서」, HR-CHIN/RA-TCHIN 기존 개발 명세. 아래 수치는 기존 보고서에서 인용했으며 이번 문서 작성 시 원본 예측 파일 및 저장소 코드를 재실행하지 않았다.

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-02
> | 기존 실험 | 결과 | 해석 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-03
> | R0 1일 OOS R² | +1.02% | 14개 선형 피처의 잠정적 신호 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-04
> | R0+비선형+pair (HR-CHIN) | +1.09% | 추가 성능 미확증 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-05
> | RA-TCHIN 희소 R1 1일 | 0.00% | 기준선 복귀 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-06
> | 다종목의 지정 pair 합성 신호 회수율 | 86% | 해당 정적 곱 학습 능력 확인 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-07
> | 실제 pair의 추가 R² | +0.008%p (p=0.60) | 지정 20쌍의 추가 예측력 미확인 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-08
> | H4 시차 pair 합성 회수율 | 13.9% | 해당 시간적 상호작용 추정/표현 문제 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-09
> | H5 국면 의존 합성 회수율 | 14.7% | 조건부 관계 추정/표현 문제 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-10
> - H4/H5는 합성시험에서 실패해 실제 자료 성과를 확증하지 않았다. **시간적 상호작용이 없는 것으로 판정할 근거가 아니다.** 반대로 정적 pair의 86% 회수율은 해당 DGP의 학습 능력이지 모든 가능한 pair의 실증적 예측력은 아니다.

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-11
> - R0 14개 값: 삼성전자 최근 5일 일별 수익률, 5/20일 수익률·변동성, KOSPI/PHLX 반도체 지수의 각 1/5/20일 수익률. 원본 config에서 정확한 column 목록 및 정의를 재현할 것.

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-12
> - R0는 2007-10~2011-10 +2.31%, 이후 2024-12까지 +0.27%(95% 구간 -0.62~+1.08%)로 약화. 사후 선정한 기간 분할이고 계수 변화의 확증은 아니다.

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-13
> - 17개 OOS 개발 windows (2007-10-05~2024-12-18, 1일 4,220 origins)를 반복 조회했다. 공개 화면 매매 조합 128개. 2024-12-19 이후는 잠금 테스트; 최종 선택 규칙을 고정하기 전 결과 조회 금지. 장기 h=60/120은 비중첩 결과 69/34개에 불과(엄밀한 ESS 아님).

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-14
> - 수정 데이터 재학습 미실시: 삼성전자/하이닉스 시가 누락 32일, 거래량 오류 및 종가 차이 196일, R² 영향 최대 0.08%p로 보고됨. 이는 새 모델의 미세 개선과 같은 차수이므로 D0에서 먼저 검증한다. panel_v2는 선택적 별도 실험 축.

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-15
> ### 연구 질문 및 차별화

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-16
> (1) 원형 가격·수익률 이력 대신 시장 고유 충격, 상대수익률, 시차 관계와 관계 변화량을 제공하면 같은 모델의 예측력이 개선되는가? (2) 경제적으로 지정된 heterogeneous lag interaction을 기존 HR-CHIN보다 낮은 분산으로 회수하는가? (3) 기존의 sparse penalty 및 OOF calibration에 더해 구조화 Bayesian prior가 작은 표본에서 추가적 위험 감소를 제공하는가?

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-17
> | 항목 | HR-CHIN v1.0 | RB-HR-CHIN |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-18
> | 입력 | 원형 시계열, exact lag/stat, 고정 lag basis | 관계형 feature bank + 원형 경로 보존 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-19
> | pair | static → low-rank lag → contextual | 사전 경제 그래프 × 서로 다른 시차/basis, 직접 곱 우선 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-20
> | 시장 국면 | Gate, regime × main | 관계변화 feature와 명시적 조건부 상호작용 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-21
> | 정규화 | Ridge/EN, sparsity, OOF shrink | 동일 Ridge 대조 + pair-group prior, lag smoothness, posterior |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-22
> | 소표본 | partial pooling 별도 | Gaussian prior, 계층적 shrink, panel hyperprior 선택 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-23
> | XAI | main/pair ledger | 관계·source·lag별 ledger, feature transform 의존성 공개 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-24
> | 목표 | 기존 target 정의 | 동일 target 유지, 세션 실험은 별도 STDF-Net |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-25
> | 교사 | 없음 | 없음 |

상태: 전제 | 기존 결과 재인용

### RB-SPEC-§1-26
> 학술적 신규성은 relational feature, distributed-lag regression, Bayesian shrinkage 각각의 발명에 있지 않다. 약신호 조건에서 사전 명시된 관계형 feature와 저차 상호작용의 결합 효과, 표현/선택/추정 실패를 분리하는 검증을 통해 연구 기여를 확인한다.

상태: 전제 | 기존 결과 재인용


## §2

### RB-SPEC-§2-01
> 자산 i, 거래일 origin t, horizon h=1/5/20/60/120, point-in-time information set \(\mathcal F_t\). Primary는 기존 1일 CC(다음 거래일 종가 log-return), 5/20 secondary, 60/120 exploratory.

상태: 실행

### RB-SPEC-§2-02
> $$
> X_{i,t}\in \mathbb R^{L\times F},\quad M_{i,t}\in\{0,1\}^{L\times F},\quad
> y_{i,t,h}=\log(P_{i,t+h}/P_{i,t}).
> $$

상태: 실행

### RB-SPEC-§2-03
> 거래소 calendar 기반 origin을 보존하고 label_end_ts를 저장한다. 기업행사/배당 정의(가격 수익률 vs total return) 사전 고정, 원자재 음수 가격은 log-return 강제 금지. 기존 lookback L 및 22/33개 그룹 차이를 먼저 재현, 첫 비교에서는 L을 고정(예: 현재 config의 120 또는 60)하며 L sweep으로 feature 효과를 혼동하지 않는다. 원형 1/5/20일 shortcut과 R0의 14개 값을 유지한다.

상태: 실행 | 가격 수익률(배당 제외)로 고정. L=120 고정, 바꿔 보지 않는다. R0의 입력은 코드 기준 15개다(원문 14개는 기존 보고서의 표기)


## §2.1

### RB-SPEC-§2.1-01
> - Korea close t cutoff 이후라는 정의가 고정되어 있으면 해당 날짜 미국 정규장 종가는 보통 아직 확정되지 않았다. 실제 available_ts <= cutoff인 가장 최근 확정 observation 사용. 미국/한국 DST, 휴장, 업종 구성 및 발표 시각 기록. 날짜명으로 대충 merge/shift하지 않는다.

상태: 실행 | 거래일 t 일봉과 그 시각까지 확정된 마지막 미국장만 쓴다. 과거의 실제 마감 시각을 날짜마다 확인하지는 않았다

### RB-SPEC-§2.1-02
> - 모든 lag는 원천 거래소의 session offset 또는 target cutoff의 aligned observation offset 중 하나를 명시한다. 서로 다른 개념을 동일한 lag로 섞지 않는다. 휴장으로 동일 원천 값이 반복되는 경우 forward-fill age와 mask로 식별하고 신규 관측이라고 표시하지 않는다.

상태: 실행 | lag는 정렬된 한국 거래일 행의 간격이다. 새 미국장이 없는 날은 결측으로 두고 반복 값을 신규 관측으로 쓰지 않는다

### RB-SPEC-§2.1-03
> - 가격과 비교수익률은 통화 기준 및 정확한 가격 측정 구간을 맞춘다. KR/US의 비동시 구간을 동일 세션 초과수익률이라 부르지 않는다. 동기 구간 확보 불가 시 asynchronous relative-return proxy로 이름을 분리하고 source end_ts/age를 기록한다.

상태: 실행 | 한국과 미국을 비교하는 값은 이름에 asof를 붙이고 `features.csv`의 aligned 열에 표시한다. 통화는 맞추지 않은 현지 통화 수익률이다

### RB-SPEC-§2.1-04
> - 본 연구 primary CC와 STDF-Net의 preopen D/OO/N 타깃은 별개이다. 새로운 개장 전 데이터/타깃의 효과를 RB-HR-CHIN architecture 성과로 혼합하지 않는다. 후속 session experiment는 동일 cutoff 및 동일 target baseline을 별도 fit.

상태: 실행 | rb/bank.py

### RB-SPEC-§2.1-05
> - 경제지표 public vintage, 기업 실적/공시 발표 timestamp, 수급의 최종 집계 시점, 조정가격의 PIT 정합성을 확인한다. 당일 데이터 공급 지연은 운영에서도 동일하게 재현한다.

상태: 실행 | 경제지표와 실적은 쓰지 않는다. 수급은 당일 장 마감 뒤 집계 값이다

### RB-SPEC-§2.1-06
> - 모든 scaling, clipping, impute, rolling beta hyperparameter, pair screening, lag dictionary/feature selector는 적법 train only; 과거 feature origin을 재생성할 때 beta 및 expected-return model은 해당 origin 이전의 관측으로 fit. Rolling statistics는 cutoff까지 관측된 이력에 대해서만 업데이트.

상태: 실행 | rb/bank.py

### RB-SPEC-§2.1-07
> - 미래 데이터/공표 timestamp 변조에 대한 feature/prediction 불변성, target maturity cutoff, calendar shift/NaN mask, train/val/test scaler fit 범위 단위검증.

상태: 실행 | rb/bank.py


## §2.2

### RB-SPEC-§2.2-01
> 기존 corrected snapshot 및 원본 snapshot을 별도로 저장. D0에서 32 시가 누락, 2023-01~02 거래량, 196 종가 차이, panel_v2 수정 효과를 same-origin으로 검증. 행 삭제 후 shift하여 horizon을 바꾸지 않는다.

상태: 실행 | D0는 STDF-Net에서 같은 날짜로 비교한 결과를 재사용한다(`experiments/stdf_net/d0_snapshot_effect.csv`)

### RB-SPEC-§2.2-02
> 필수 필드: asset_id, source_id, variable_group, exchange_tz, trade_date, source_session_id, observed_ts, available_ts, origin_cutoff_ts, source_window_start/end, value, mask, age, currency, adjustment_id, vintage, feature_id, relation_id, lag_a/b, target_id, label_end_ts, snapshot_hash. Optional external source는 과거 정보 시점이 확인되는 경우만 추가; 확보하지 못했으면 missing/unavailable로 보고한다.

상태: 보류 | 권장 형식. 기존 스냅샷 형식(날짜, 값, mask, age)을 그대로 쓴다. feature의 출처, 창, lag, 관측 비율은 `features.csv`에 있다


## §3

### RB-SPEC-§3-01
> 원자료로부터 계산된 관계형 변수는 전체 원자료에 이미 포함된 정보의 함수이다. 엔트로피가 자동 증가하는 것은 아니다. 표현을 바꾸어 적은 데이터에서 학습하기 쉬운 inductive bias를 제공하는 것이 목적이다. 새 데이터 소스(event/수급 등) 확장은 별도 ablation으로 정보 증가와 feature 변환을 구분한다.

상태: 전제


## §3.1

### RB-SPEC-§3.1-01
> 동일 통화 및 비교 가능한 관측 구간의 누적 로그수익률:

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-02
> $$
> R_{j,t}^{(h)}=\sum_{k=0}^{h-1}r_{j,t-k},\qquad
> u_{ij,t,h}^{\mathrm{rel}}=R_{i,t}^{(h)}-R_{j,t}^{(h)}.
> $$

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-03
> 시장/업종 exposure를 반영한 버전:

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-04
> $$
> u_{ij,t,h}^{\beta}=R_{i,t}^{(h)}-\hat\beta_{ij,t^-}R_{j,t}^{(h)}.
> $$

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-05
> \(\hat\beta_{ij,t^-}\)는 해당 관계형 feature가 측정하는 현재 구간을 포함하지 않는 과거 aligned return으로 추정하는 기본안(예: rolling 60/120 matured rows에서 ridge + intercept). Beta 추정 창의 선택은 과거 검증으로 제한. 동시 구간이 불확실하면 별도의 as-of proxy. 예시 target-self와 peer의 수익률을 계산하는 경우 target price는 origin t까지 확정된 것만 반영.

상태: 실행 | 과거 120일, 절편 포함 ridge. 창은 고정하고 고르지 않는다

### RB-SPEC-§3.1-06
> | relation_id | 예시 | 가설 |

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-07
> | rel_ss_skh | 삼성전자 - SK하이닉스 | 국내 반도체 종목 간 상대강도 |

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-08
> | rel_ss_kospi | 삼성전자 - KOSPI | 시장 대비 초과 움직임 |

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-09
> | rel_ss_sector | 삼성전자 - 국내 반도체 peer basket | 업종 상대수익률 |

상태: 실행 | 하이닉스 포함 8개 국내 반도체 회사의 동일가중, 삼성전자 제외. 오늘의 업종 이름으로 골랐다

### RB-SPEC-§3.1-10
> | rel_nvda_nasdaq | NVDA - NASDAQ benchmark | 미국 기술주 대비 고유 움직임 |

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-11
> | rel_sox_market | PHLX semiconductor index - 미국 시장 | 업종 상대강도 |

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-12
> | rel_ss_us_sector_asof | 삼성전자 - 최신 확정 SOXX 또는 SOX proxy | 비동시 정보 전달 가설 |

상태: 실행 | rb/bank.py `build` (A, A-beta)

### RB-SPEC-§3.1-13
> h=1/5/20 초기. 비교 벤치마크와 자산이 서로 포함되는 효과는 leave-one-out peer 및 raw market factor 대조. Relative return을 mean-reversion 신호로 강제하지 않으며 residualized feature만 사용해 시장 공통 신호를 모두 삭제하지 않는다. Base raw path를 보존.

상태: 실행 | 업종 묶음에서 삼성전자를 뺐다. 원래 수익률만 넣은 대조(A-raw)를 함께 보고


## §3.2

### RB-SPEC-§3.2-01
> 명시적 heterogeneous lag pair:

상태: 실행 | rb/pairs.py, rb/bank.py (B)

### RB-SPEC-§3.2-02
> $$
> I_{jk,t}^{(a,b)}=\gamma_{jk,a,b}\,x_{j,t-a}\,x_{k,t-b},
> \quad a,b\in\mathcal L.
> $$

상태: 실행 | rb/pairs.py, rb/bank.py (B)

### RB-SPEC-§3.2-03
> j/k의 a/b가 다르면 비대칭 시간 척도의 관계. 동일 시점의 곱은 static comparator. j<k 고정 canonical ordering 및 a,b assignment 명시(중복 permutation을 별도 변수로 사용 금지). p=22, lag 60개를 모두 양쪽에 허용하면 서로 다른 그룹 pair 후보만 \( {22\choose2}60^2=831{,}600 \). 약 2,500~3,000 daily rows로 직접 추정하기에 불리하다. 따라서 raw all-pairs sweep 금지.

상태: 실행 | rb/pairs.py, rb/bank.py (B)

### RB-SPEC-§3.2-04
> 두 방식 분리:

상태: 실행 | rb/pairs.py, rb/bank.py (B)

### RB-SPEC-§3.2-05
> 1. lag-grid: \(\mathcal L=\{0,1,5,20\}\) 중 사전 지정 소수. offset 의미는 as-of aligned trading timestamps. 0은 해당 origin의 사용 가능한 마지막 관측.

상태: 실행 | nvda, hynix, usd_krw의 0/1/5/20일 전 값(E2-exact)

### RB-SPEC-§3.2-06
> 2. window/basis: 최근 1/5/20 거래일 누적 return 또는 비중첩 1, 2~5, 6~20, 21~60 구간 평균. cumulative windows와 exact lag는 개념이 다르므로 별도 feature ID 및 normalization. 1/5/20은 초기 가설이지 모든 변수의 최적 lag가 아님.

상태: 실행 | 비중첩 평균(E2)과 누적(E2-cum)을 따로 비교

### RB-SPEC-§3.2-07
> $$
> u_{j,t,a}=
> \frac{\sum_{\ell=0}^{L-1}B_a(\ell)M_{j,t-\ell}x_{j,t-\ell}}
> {\epsilon+\sum_{\ell=0}^{L-1}|B_a(\ell)|M_{j,t-\ell}},
> \quad
> I_{jk,t}=\sum_{(a,b)\in\mathcal B_{jk}}\gamma_{jk,a,b}u_{j,t,a}u_{k,t,b}.
> $$

상태: 실행 | rb/pairs.py, rb/bank.py (B)

### RB-SPEC-§3.2-08
> basis는 train-fitted scale 또는 fixed windows. 합/평균 정규화가 cumulative return 단위를 바꾸는 것에 주의. 완전히 missing이면 invalid token으로 처리하고 mask/age 및 fallback; denominator epsilon으로 허위 zero-return을 생성하지 않는다. 최초는 exact features, SNR 검증 후 low-rank/learnable temporal projection을 추가.

상태: 실행 | rb/pairs.py, rb/bank.py (B)

### RB-SPEC-§3.2-09
> 사전 그래프 \(\mathcal E\) 예시: NVDA×USD/KRW, PHLX/SOXX×삼성전자 상대수익률, SK하이닉스×삼성전자 변동성, market volatility×target momentum, FX×원유 충격. pair 10~20개, pair당 lag-dyad 1~4개, 최대 40~80 columns 시작. 실제 select는 train-only, 정적 pair 및 Ridge 대조. 모든 lag combinations 추가보다 경제적으로 plausible edge를 먼저 기록. 곱은 train marginal standardization 후 product centering/scaling. 예측 cutoff 이전의 변수만 사용; 과거 상관 또는 Granger-style predictive association이 인과효과를 증명하지 않는다.

상태: 실행 | 17쌍, 곱 60개. 목록은 configs/rb_hr_chin.yaml


## §3.3

### RB-SPEC-§3.3-01
> $$
> \rho_{ij,t}^{(W)}=\operatorname{Corr}\{r_{i,s},r_{j,s}:s\in[t-W+1,t]\},\quad
> \Delta\rho_{ij,t}=\rho_{ij,t}^{(20)}-\rho_{ij,t}^{(60)}.
> $$

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-02
> lagged dependence:

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-03
> $$
> \rho_{j\leadsto i,t}^{(W,\ell)}=
> \operatorname{Corr}_{s\in[t-W+1,t]}(r_{j,s-\ell},r_{i,s}),\quad\ell\ge0.
> $$

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-04
> 두 계열은 as-of available history 또는 exact paired intervals를 명시. 미래 label \(r_{i,t+1}\)을 rolling window에 넣지 않는다. W=20/60, min valid 15/45(가설), variance floor, observation age/count를 함께 기록. 교차상관의 peak lag를 dev 전체에서 고르는 대신 지정 lag 0/1/5 비교. n_eff는 표본 수와 다르므로 naive i.i.d. Fisher-Z SE를 곧이곧대로 사용하지 않는다.

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-05
> Shrinkage diagnostic 예시:

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-06
> $$
> \tilde\rho_t=(1-\omega_t)\rho_t+\omega_t\rho_{\mathrm{ref}},\quad 0\le\omega_t\le1.
> $$

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-07
> Reference 0 또는 long-window corr, weight는 train-only validation/min coverage rule. Fisher-z domain shrinkage는 선택적 대조. 다수 correlated features를 공분산 입력으로 쓰는 경우 pairwise deletion으로 만든 correlation matrix가 PSD가 아닐 수 있으므로 PSD shrinkage/joint complete-case 방법 사용. 상대 feature는 independent scalar로 사용 가능.

상태: 실행 | 기준은 과거 250일 상관. 가중치는 과거 행만으로 정한다. Fisher-z는 선택 사항이라 하지 않았고 공분산 행렬은 만들지 않는다

### RB-SPEC-§3.3-08
> 추가 후보:

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-09
> - Rolling beta 및 beta-change (20/60 또는 60/120), past-only ridge;

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-10
> - Relative volatility: log(\(\sigma_i/ \sigma_j\)) (floor);

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-11
> - Spread z-score: \( (q_t-\bar q_{\mathrm{past}})/s_{\mathrm{past}} \), 잔차/relative return q에 사용. price level spread의 정상성 및 공적분은 별도 검토; mean reversion 강제 금지.

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-12
> - Volatility regime × target momentum explicit product; H5의 known sign-reversal synthetic으로 검증. 시장 국면 indicator는 실제 cutoff에 관측 가능한 값으로 정의.

상태: 실행 | rb/bank.py (C, C-shrunk)

### RB-SPEC-§3.3-13
> 단기 correlation/rolling beta는 추정 변동이 크고 다중 비교에 민감하다. 원본 input에서 이미 학습된 정보를 중복 추가할 가능성을 group leave-one-out 및 matched dimension 실험으로 평가.

상태: 실행 | rb/bank.py (C, C-shrunk)


## §3.4

### RB-SPEC-§3.4-01
> 예시:

상태: 실행 | rb/bank.py (D)

### RB-SPEC-§3.4-02
> $$
> r_{\mathrm{NVDA},t}=
> \hat\alpha_{t^-}+\hat\beta_{t^-}r_{\mathrm{NASDAQ},t}+\epsilon_{\mathrm{NVDA},t}.
> $$

상태: 실행 | rb/bank.py (D)

### RB-SPEC-§3.4-03
> $$
> z^{\mathrm{shock}}_{\mathrm{NVDA},t}=r_{\mathrm{NVDA},t}-\hat\alpha_{t^-}-\hat\beta_{t^-}r_{\mathrm{NASDAQ},t}.
> $$

상태: 실행 | rb/bank.py (D)

### RB-SPEC-§3.4-04
> 해당 종목/시장 return 둘 다 origin cutoff 이전 실현된 경우에만 계산. 표본의 과거 구간으로 exposure를 추정하고 current observed return을 조건화한 residual feature. 미래 expected return/정답을 추정하는 별도 교사가 아니다. 시장과 업종 common factor를 제거할 때 raw feature path를 유지한다. 경우에 따라 순수 forecast innovation \(r_{j,t}-E[r_{j,t}\mid\mathcal F_{t^-}]\)과 동시간 factor-adjusted residual은 다른 개념임을 명명에 반영한다. Cross-fit rolling residual benchmark는 beta fit/scale이 test observation으로 오염되지 않게. Shock standardization은 past volatility \(\sigma_{j,t^-}\)를 사용한다.

상태: 실행 | rb/bank.py (D)

### RB-SPEC-§3.4-05
> 예시 pair:

상태: 실행 | rb/bank.py (D)

### RB-SPEC-§3.4-06
> $$
> I_t=z^{\mathrm{shock}}_{\mathrm{NVDA},t-\ell_a}
>   \cdot z_{\mathrm{USD/KRW},t-\ell_b}.
> $$

상태: 실행 | rb/bank.py (D)

### RB-SPEC-§3.4-07
> 예상 부호를 강제하지 않으며 post-hoc 선택 방지. 동시간 factor residual은 시장의 움직임을 제거하므로 예측력 있는 공통 신호를 삭제할 수 있다. raw-only, residual-only, both를 독립 비교.

상태: 실행 | rb/bank.py (D)


## §3.5

### RB-SPEC-§3.5-01
> 외국인·기관 순매수, 거래량/회전율/공매도 관련 관측, 실적 및 공시 surprise, 추정치 변경 등은 가격 변환이 아니라 신규 정보일 수 있다. 데이터 공개/정정 시점 및 과거 vintage 접근 가능성을 검증한 이후에만 추가. 무료 데이터/실제 API 확보 및 coverage를 확인하지 않았으므로 수집 가능성을 보장하지 않는다. 원천 변경을 하나의 실험 요소로 분리.

상태: 실행 | 거래량, 외국인·기관·연기금 순매수(E8). 공매도, 실적, 추정치는 시점이 확인된 자료가 없어 넣지 않았다

### RB-SPEC-§3.5-02
> | Family | 예시 초기 변수 수 가설 | 테스트 |

상태: 실행

### RB-SPEC-§3.5-03
> | A relative return | 6~12 | raw return 대비 |

상태: 실행

### RB-SPEC-§3.5-04
> | B cross-lag | 4~12 lag summaries + 10~80 explicit products(조건부) | exact/static/dyad |

상태: 실행

### RB-SPEC-§3.5-05
> | C dependence | 4~10 | rolling vs shrunk |

상태: 실행

### RB-SPEC-§3.5-06
> | D shock | 3~8 | raw / shock / both |

상태: 실행

### RB-SPEC-§3.5-07
> | E new data | source coverage 기준 | 별도 실험 |

상태: 실행 | E8-flow, E8-volume

### RB-SPEC-§3.5-08
> 개수는 초기 budget이지 최적값이 아니다. 각 family에서 원천 데이터와 정보 cutoff를 맞추고 불필요하게 feature dimension이 늘지 않도록 한다. 처음에는 family별 small R0를 따로 시험하고 E5에서 통과한 group만 결합한다. Lag interaction product의 실험은 E5-P/E6에서 별도 효과로 분리한다.

상태: 실행


## §4.1

### RB-SPEC-§4.1-01
> $$
> z_t=\big[z_t^{\mathrm{raw}},z_t^{\mathrm{rel}},z_t^{\mathrm{lag}},
> z_t^{\mathrm{dep}},z_t^{\mathrm{shock}}\big].
> $$

상태: 실행 | rb/stages.py `linear`, `e5`

### RB-SPEC-§4.1-02
> 각 family는 모델이 사용 가능한 확정 이력으로 계산된 feature vector이며 원본 lookback matrix를 보존한다. 초기는 고정 feature extraction/표준화, attention encoder는 후속 후보. R0-E0는 기존 14개 raw features, R0-E1~5는 **모델 구조는 그대로** 유지하면서 feature bank를 추가한 Ridge.

상태: 실행 | attention encoder는 후속 후보라 하지 않았다

### RB-SPEC-§4.1-03
> $$
> m_{t,h}=\frac1{|\mathcal I_{t,h}|}\sum_{s\in\mathcal I_{t,h}}y_{s,h},\quad
> \mathcal I_{t,h}=\{s:\mathrm{labelEnd}(s,h)\le \mathrm{cutoff}(t)\}.
> $$

상태: 실행 | rb/stages.py `linear`, `e5`

### RB-SPEC-§4.1-04
> $$
> b_{t,h}=m_{t,h}+\lambda_{L,h}\,\beta_h^\top z_t.
> $$

상태: 실행 | rb/stages.py `linear`, `e5`

### RB-SPEC-§4.1-05
> b는 E5에서 검증된 feature-R0 또는 raw-R0/historical mean 중 사전 절차로 선택한 lower forecast. 모든 $\beta$, preprocessing, lambda_L는 past-only. Feature bank가 개선하지 않으면 raw-R0 유지한다.

상태: 실행 | 과거 구간에서 통과한 family가 없으면 그 구간은 R0 그대로다


## §4.2

### RB-SPEC-§4.2-01
> $$
> d_{\theta,h}(X_t)=\sum_g a_{g,h}(u_{g,t})
> +
> \sum_{(j,k)\in\mathcal E}
> \sum_{(a,b)\in\mathcal B_{jk}}\gamma_{jk,a,b,h}u_{j,t,a}u_{k,t,b}.
> $$

상태: 실행 | rb/stages.py

### RB-SPEC-§4.2-02
> Nonlinear main function은 small spline/GAM 또는 width 4/8 MLP. 초기는 main과 direct pair를 분리. 먼저 frozen dictionary에 대한 Ridge product probe(E5-P), 그다음 HR-CHIN(E6)과 같은 primitive 정보/lag/pair budget의 nonlinear main 및 조건부 branch를 비교. E5-P의 제품을 이미 base에 넣는 경우 CHIN correction이 동일 design을 중복 사용하지 않도록 control/orthogonalization을 train reference에서만 수행하고 각각의 ablation을 명시한다. Contextual gate는 다음 단계:

상태: 실행 | 스플라인과 작은 신경망(E6-M, E6-M-net). E5-P의 곱을 base에 넣지 않으므로 중복 설계가 없다

### RB-SPEC-§4.2-03
> $$
> I_{jk,t}^{\rm ctx}=g_{jk}(c_t)\,I_{jk,t},\quad g_{jk}(c)=\tanh(w_{jk}^\top c+b_{jk}).
> $$

상태: 조건 미충족으로 보류 | 합성시험에서는 학습했다(E6-P-gate). 실제 자료는 §11의 3번 조건에 따른다

### RB-SPEC-§4.2-04
> 부호·scale 비식별성 존재. Gate/Attention 값을 중요도 또는 인과적 효과로 해석하지 않는다. Relational feature는 원래 다변수 함수이므로 main effect라는 용어는 **feature-space**에서의 주효과이며 original variable-space 순수 1차 효과가 아니다.

상태: 실행 | rb/stages.py


## §4.3

### RB-SPEC-§4.3-01
> $$
> e_{t,h}=y_{t,h}-\hat b_{t,h}^{\mathrm{OOF}},\quad
> \min_\theta \sum_{t,h}w_{t,h}\left[(e_{t,h}-d_{\theta,h}(X_t))/s_h\right]^2+\Omega(\theta).
> $$

상태: 실행 | rb/stages.py `residual_walk`, `finish`

### RB-SPEC-§4.3-02
> OOF base는 당시 적법한 과거 snapshot/split/selection/calibration을 모두 재현한 값. 같은 데이터를 fit한 in-sample prediction을 OOF라 부르지 않는다. 새 CHIN branch는 actual target의 residual을 학습하며 외부 교사 모델의 prediction을 모방하지 않는다. Composite OOF pipeline은 더 뒤쪽 validation에서 whole hierarchy를 fit하고 예측해야 calibration 대상 correction이 truly out-of-sample이다. 최종 base refit과 OOF base의 차이를 진단한다.

상태: 실행 | rb/stages.py `residual_walk`, `finish`

### RB-SPEC-§4.3-03
> $$
> \hat\mu_{t,h}=b_{t,h}+\lambda_{C,h}d_{\theta,h}(X_t),\quad
> \lambda_{C,h}^*=\operatorname{clip}_{[0,1]}
> \frac{\sum_t e_t d_t}{\sum_t d_t^2+\eta_h}.
> $$

상태: 실행 | rb/stages.py `residual_walk`, `finish`

### RB-SPEC-§4.3-04
> Calibration은 모델 선택에 사용하지 않은 과거 OOF block에서 새 branch만 축소. lambda_C=0이면 이전 base exactly. h별 raw/fit/calibrated 값, amplitude, corr(e,d), conditional loss, activated fraction, lambda 모두 기록. 이전 R0와 별개 CHIN을 단순 합산하지 않는다. Context별 lambda를 독립적으로 늘리기 전에 충분한 정보량 확인. Bayesian posterior shrink와 OOF calibration은 중복 축소이므로 uncalibrated posterior mean, calibrated posterior mean, Ridge control을 비교한다.

상태: 실행 | raw, fixed, se0, 보정 결과를 `results.csv`에 모두 적는다. 국면별 lambda는 만들지 않았다


## §5.1

### RB-SPEC-§5.1-01
> E5-P의 interaction design \(Z\in\mathbb R^{n\times q}\) (표준화 explicit products/lag terms)와 실제 lower-stage residual \(\mathbf e\)로 시작.

상태: 실행 | rb/bayes.py `gaussian_posterior`, rb/evaluate.py `equivalence`

### RB-SPEC-§5.1-02
> $$
> \mathbf e\mid\gamma,R\sim \mathcal N(Z\gamma,R),\qquad
> \gamma\sim \mathcal N(\mu_0,\Lambda_0^{-1}).
> $$

상태: 실행 | rb/bayes.py `gaussian_posterior`, rb/evaluate.py `equivalence`

### RB-SPEC-§5.1-03
> R은 처음에는 \(\sigma^2 I\), 다음 대조는 past volatility에 기반한 diagonal R. 겹치는 horizon, 자산 공통 충격 및 OOF residual의 의존성이 남으면 iid Gaussian likelihood는 근사이며 posterior credible interval이 과도하게 좁을 수 있다. 별도 block uncertainty 및 posterior calibration. 평균 예측이 관심이므로 standardized likelihood가 실현 MSE를 악화시키지 않는지 평가.

상태: 실행 | sigma² I(기본)와 과거 변동성 대각(E7-1-het)

### RB-SPEC-§5.1-04
> $$
> \Lambda_n=\Lambda_0+Z^\top R^{-1}Z,\quad
> \mu_n=\Lambda_n^{-1}(\Lambda_0\mu_0+Z^\top R^{-1}\mathbf e),
> \quad \Sigma_n=\Lambda_n^{-1}.
> $$

상태: 실행 | rb/bayes.py `gaussian_posterior`, rb/evaluate.py `equivalence`

### RB-SPEC-§5.1-05
> \(\mu_0=0,\Lambda_0=\lambda I,R=\sigma^2 I\)이면 posterior mean=MAP=Ridge(정규화 계수 일치 시). 단순 Gaussian Bayesian Ridge만으로는 기존 Ridge보다 점예측이 개선된다는 근거가 없다. Structured prior, parameter pooling 및 uncertainty를 별도로 검증한다.

상태: 실행 | rb/bayes.py `gaussian_posterior`, rb/evaluate.py `equivalence`


## §5.2

### RB-SPEC-§5.2-01
> 각 pair의 ordered design coefficient vector \(\gamma_{jk}\in\mathbb R^{q_{jk}}\):

상태: 실행 | rb/bayes.py `shape`, `hierarchical`

### RB-SPEC-§5.2-02
> $$
> \tau_{jk}\sim\mathrm{HalfNormal}(\sigma_\tau),\quad
> \gamma_{jk}\mid\tau_{jk},\kappa
> \sim \mathcal N(0,Q_{jk}^{-1}),
> $$

상태: 실행 | rb/bayes.py `shape`, `hierarchical`

### RB-SPEC-§5.2-03
> $$
> Q_{jk}=\tau_{jk}^{-2}\,[I+\kappa D_{jk}^\top D_{jk}],\qquad \kappa\ge0.
> $$

상태: 실행 | rb/bayes.py `shape`, `hierarchical`

### RB-SPEC-§5.2-04
> \(D_{jk}\)는 의미가 동일한 ordered lag끼리의 차분 행렬. 1/5/20 cumulative windows나 불규칙 dyad를 임의의 순서로 인접하다고 가정하지 않는다. 예: fixed b에 대해 연속 a의 차분, 또는 2D dyad grid의 가로/세로 인접 차분; spacing에 따른 penalty scaling. \(I\) 항으로 precision을 proper/SPD로 보장. \(\kappa=0\) 대조는 독립 pair-group Gaussian shrink. \(\tau_{jk}\)는 group shrinkage strength, \(\kappa\)는 lag smoothness. First implementation: fixed global \(\tau\), \(\kappa\) grid 0/1/10(standardized coefficients) 및 small pair groups. 이후 half-normal hierarchical \(\tau_{jk}\) (PyMC/NumPyro, CPU small NUTS or Laplace/VI check). 구체 scale는 train residual variance와 표준화에 맞게 정의하고 dev에서 사전 제한. 신호가 여러 coefficient에 약하게 분산된 상태에서 L1보다 Gaussian prior가 유리할 수 있으나, 실제 prior misspecification/strong shrink가 유의미한 급격한 lag peak를 제거할 수도 있다.

상태: 실행 | rb/bayes.py `shape`, `hierarchical`

### RB-SPEC-§5.2-05
> MAP objective:

상태: 실행 | rb/bayes.py `shape`, `hierarchical`

### RB-SPEC-§5.2-06
> $$
> \min_\gamma\frac12(\mathbf e-Z\gamma)^\top R^{-1}(\mathbf e-Z\gamma)
> +\frac12(\gamma-\mu_0)^\top\Lambda_0(\gamma-\mu_0).
> $$

상태: 실행 | rb/bayes.py `shape`, `hierarchical`

### RB-SPEC-§5.2-07
> Hyperprior 학습은 train에서만. 전체 Bayesian model은 marginal posterior로 tau/σ uncertainty를 통합, MAP plug-in은 empirical Bayes 근사로 구별. Half-normal, Student-t likelihood 및 horseshoe/spike-and-slab은 우선순위를 낮추고 known sparse vs diffuse weak-signal DGP에서 필요성 검증. Teacher-free.

상태: 실행 | 쌍별 half-normal 척도는 MCMC로 적분(E7-1-hier), 최빈값 대입은 E7-1-mode. horseshoe와 Student-t 가능도는 원문이 후순위로 둔 항목이라 하지 않았다


## §5.3

### RB-SPEC-§5.3-01
> 동일 feature schema/단위의 여러 자산에서 shared effects를 학습. 개별 자산이 target (Samsung only 평가 아님)일 때 원천 predictor availability를 공통 cutoff에서 검사.

상태: 실행 | rb/transfer.py

### RB-SPEC-§5.3-02
> $$
> \gamma_{i,jk}\mid\gamma_{g(i),jk},T_{jk}\sim
> \mathcal N(\gamma_{g(i),jk},T_{jk}),\qquad
> \gamma_{g,jk}\sim \mathcal N(\bar\gamma_{jk},S_{jk}).
> $$

상태: 보류 | 두 단계 계층 대신 원문의 대안(5.3-04, posterior transfer)을 구현했다. 업종 집단 평균은 두지 않는다

### RB-SPEC-§5.3-03
> 기본: independent, pooled, partial pooled Ridge 대조 후 Bayesian hierarchy. Panel의 같은 날짜 market shock 때문에 자산 개수가 N배 늘어도 독립 표본이 N배가 아니다. 날짜별 동시 분할, same-day shared shock/factor effects 또는 date block resampling. 전체 panel 효과와 Samsung-specific 결과 별도. Survivor-only 구성과 look-ahead membership 금지.

상태: 실행 | 삼성만(own), 공통(pooled), 부분 공유(E7-2) 비교. 날짜마다 가중치 1

### RB-SPEC-§5.3-04
> Posterior transfer alternative: source assets의 train-only posterior를 삼성전자 prior로 사용하고 타깃 실제 관측으로 갱신:

상태: 실행 | rb/transfer.py

### RB-SPEC-§5.3-05
> $$
> p(\gamma_i\mid D_i,D_{\mathrm{rel}})
> \propto p(D_i\mid\gamma_i)\,p_{\mathrm{rel}}(\gamma_i).
> $$

상태: 실행 | rb/transfer.py

### RB-SPEC-§5.3-06
> 이는 관련 자산과 target이 조건부 독립이고 파라미터 계층의 정합성이 있는 경우의 이상적 표현. 실제 prior는 관련 자산의 predictive hyperdistribution 또는 완화된 covariance를 사용하고, sigma inflation / discounting / zero-centered prior control로 negative transfer 확인. 동일 삼성전자 관측을 source posterior 및 target likelihood에 이중 반영하지 않는다. 공통 날짜 shock이 상관되어 있으면 naive independent likelihood 금지; joint hierarchy 또는 conservative shrinkage. 기존 사용자 선호상 외부 예측값/교사 모사 없음.

상태: 실행 | 공분산 2배 할인, 평균 0 prior 대조(E7-2-zero). 삼성전자는 출처 자산에 넣지 않는다


## §5.4

### RB-SPEC-§5.4-01
> 고정 Gaussian residual model에서 새 feature \(z_*\)에 대해:

상태: 실행 | rb/evaluate.py `distributions`

### RB-SPEC-§5.4-02
> $$
> \mathbb E[e_*\mid z_*,D]=z_*^\top\mu_n,\quad
> \operatorname{Var}(e_*\mid z_*,D)=R_*+z_*^\top\Sigma_n z_*.
> $$

상태: 실행 | rb/evaluate.py `distributions`

### RB-SPEC-§5.4-03
> 이는 base fixed 및 conditional likelihood 가정에 따른 residual predictive uncertainty. base parameter uncertainty, interaction/market covariance, sigma hyperparameter, OOF calibration의 uncertainty를 모두 포함했다고 주장하지 않는다. Base uncertainty 및 calibrated scaling은 joint predictive sampling 또는 별도 calibrated residual likelihood로 검증. Posterior credible interval, predictive interval, OOS coverage 구분. Student-t noise/model 비교 시 scale vs std 구분, log-return mean을 exp한 값을 기대가격으로 간주하지 않는다. 비절단 Student-t log return은 exp moment 문제가 있음. 확률지표 NLL/CRPS/PIT/coverage를 mean OOS R²와 분리.

상태: 실행 | 상위 단계만의 불확실성이라고 결과 문서에 적는다


## §6

### RB-SPEC-§6-01
> $$
> \hat\mu_{t,h}=m_{t,h}+\lambda_L\sum_m\beta_m z_m
> +\lambda_C\left(\sum_g a_g+\sum_{jk,ab}I_{jk,ab}\right).
> $$

상태: 실행 | rb/evaluate.py `explain`, `ledger.csv`, `products.csv`

### RB-SPEC-§6-02
> raw, family, source, pair, lag-dyad, regime, posterior coefficient/interval, shrink/fallback ledger를 저장. Ledger의 합은 prediction과 일치(허용 오차). 다만 correlated variables, relative features, shock/rolling correlation이 여러 원변수에 의존하므로 original-variable decomposition은 고유하지 않다. 같은 relative return을 구성하는 두 원변수의 perturbation은 모든 파생 feature를 다시 산출해야 한다. 동적 gate에 다른 feature가 포함되면 implicit high-order 효과가 존재. ANOVA purification/SHAP 비교는 참조분포와 실제 correlated input 가정에 따라 별도 연구. Pair contribution 및 posterior sign probability는 모델 내 predictive association이며 causal explanation이 아니다.

상태: 실행 | rb/evaluate.py `explain`, `ledger.csv`, `products.csv`


## §7

### RB-SPEC-§7-01
> 실제 X의 상관·결측·availability를 유지하고 의도된 신호를 심는다. train-only standardize S 후:

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-02
> $$
> Y^{\mathrm{syn}}=\sqrt\rho S(X)+\sqrt{1-\rho}\epsilon,
> \quad \rho\in\{0,0.01,0.03,0.10\}.
> $$

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-03
> iid Gaussian noise 기본, shared market shock, volatility clustering, fat tail은 robustness. 비동기 data synthetic에서도 label generation이 cutoff 이전 정보에 의존해야 한다. Oracle은 평가 기준일 뿐 학습에 teacher로 전달하지 않는다. 알려진 feature/lag를 사용하는 Ridge는 합성 target으로 직접 coefficient fit.

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-04
> | DGP | Signal 예시 | 진단 목적 |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-05
> | Null | no signal | 선택 편향, false activation |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-06
> | Linear | recent 5d own return | 기존 R0 신호 보존 |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-07
> | Relative | market-adjusted relative return | A family 표현력 |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-08
> | Lead-lag | NVDA lag1 × FX lag5 (실제로 available인 값만) | H4 heterogeneous lag |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-09
> | Regime | target lag × observed regime, sign reversal | H5 context |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-10
> | Shock | residual surprise × FX | D family |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-11
> | Dependence | rolling relation change × return | C family |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-12
> | Diffuse vs sparse lag | 여러 작은 coefficient vs 단일 peak | Bayesian smooth prior bias/variance |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-13
> | Incremental | linear + 약한 relation/pair | R0를 해치지 않는 추가 효과 |

상태: 실행 | rb/synthetic.py

### RB-SPEC-§7-14
> | Panel optional | shared pair + asset-specific perturbation | hierarchy/negative transfer |

상태: 보류 | 선택 항목. 실제 자료의 E7-2 대조로만 확인한다

### RB-SPEC-§7-15
> Direct planted-feature Ridge → fixed basis Ridge → explicit pair Ridge → Bayesian pair → HR-CHIN nonlinear. 동일 synthetic label/origin/split/seed로 representation vs statistical estimation vs optimization 분리. Basis projection과 exact lag extraction 테스트. 5개 window+4~8 seed를 사전 고정. Recovery=100×R²_model/R²_oracle (동일 dates/denominator; 분모 0 이하/매우 작으면 recovery 미보고, raw MSE 및 known-signal estimation error). 3% 신호 회수율 50%는 기존 heuristic gate이며 회수율·각 DGP failure·seed 분산·null false activation을 같이 보고한다. 1% 신호는 particularly difficult. H4/H5가 다시 실패하면 actual data에서 복잡 architecture를 확대하지 않는다. Static pair의 기존 86% 회수율과 비교하려면 동일 DGP/seed/date/metric을 재현해야 한다.

상태: 변경 | 시드 1개(DEVIATIONS.md). 나머지는 실행. 기존 HR-CHIN 합성 정답과 같은 자료로도 다시 쟀다


## §8

### RB-SPEC-§8-01
> | ID | 모델 | 설명변수 / 목적 |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-02
> | D0 | R0 | 기존 및 corrected snapshot 비교, exact 14개 재현 |

상태: 실행 | STDF-Net의 D0 결과 재사용

### RB-SPEC-§8-03
> | E0 | Raw R0 | existing 14 features |

상태: 실행 | 코드의 입력은 15개

### RB-SPEC-§8-04
> | E1 | R0 | + Family A (relative) |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-05
> | E2 | R0 | + Family B (lag summaries, 곱은 별도) |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-06
> | E3 | R0 | + Family C (dependence) |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-07
> | E4 | R0 | + Family D (shock) |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-08
> | E5 | R0 | inner에서 채택된 family 결합 |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-09
> | E5-L | E5 family leave-one-out | 조합 이득 및 중복 |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-10
> | E5-P | R0 + explicit product Ridge | 동일 primitive/지정 dyad의 곱 효과 |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-11
> | E6-M | HR-CHIN + E5 nonlinear main | main effect |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-12
> | E6-P | HR-CHIN + same primitive/lag/pair as E5-P | nonlinear/gate 추가 가치 |

상태: 조건 미충족으로 보류 | 합성시험에서는 학습했다. 실제 자료는 §11의 3번 조건에 따른다

### RB-SPEC-§8-13
> | E7-0 | E5-P 또는 E6 last-layer Gaussian (isotropic) | Ridge equivalence 확인 |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-14
> | E7-1 | Structured group & smooth prior | Bayes 독립 이득 |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-15
> | E7-2 | Hierarchical/panel prior (선택) | partial pooling/negative transfer |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-16
> | E8 | 새로운 데이터 family E | 신규 source 정보 효과 |

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-17
> | R2/loop | axial attention/loop, optional | E6/E7 성능 입증 후 |

상태: 조건 미충족으로 보류 | E6과 E7이 R0보다 낫다고 확인된 뒤에만 한다

### RB-SPEC-§8-18
> 모든 E1~E4는 **같은 R0 구조, outcome, preprocessing, regularization tuning budget**으로 별개 비교. E2의 단순 lag feature와 E5-P product의 효과 혼용 금지. E5는 전체 dev에서 최고인 family 목록을 그대로 테스트에 넘기지 말고 inner-only selection rule로 고정, 그 안에서 family leave-one-out. Family별 feature count/complexity 비교, 동일 feature data/time coverage, 결측으로 sample set이 다르면 common-origin intersection sensitivity와 fallback-inclusive score 모두 기록. 원형만 vs 관계형만 vs raw+relation로 새 표현의 추가 가치를 검증.

상태: 실행 | rb/evaluate.py

### RB-SPEC-§8-19
> E5-P/E6는 가능한 같은 explicit pair dictionary/feature information을 공유한다. 같은 정보에서 Ridge product와 nonlinear branch를 비교해야 구조 효과를 주장할 수 있다. E7의 prior가 단순 ridge와 동일한 경우 posterior mean 일치 확인으로 구현 오류를 제거한다. Optional 신규 data/timing 변경은 E8 또는 STDF-Net 별도 트랙, architecture gain으로 해석 금지.

상태: 실행 | rb/evaluate.py


## §9.1

### RB-SPEC-§9.1-01
> Train/inner selection/별도 past OOF calibration/outer를 chronological order로 유지. h별 label maturity(실제 end timestamp) 경계 purge. Scaler, beta, lag transforms, availability masks, pair universe, prior/hyperparameter selection은 해당 시점 past-only. 다종목 panel은 같은 날짜 전 자산 동시 split, 날짜 단위 batch 및 aggregate loss. 배치 간 서로 다른 origin을 attention으로 섞지 않는다.

상태: 실행 | hr/core.py, rb/stages.py `accept`

### RB-SPEC-§9.1-02
> 현재 17 dev windows는 반복 실험에 사용돼 이미 탐색 데이터임. 2024-12-19 이후 잠금 테스트에 feature selection, parameter search, threshold tuning, model choice 금지. Freeze config, selection rule, training/update frequency, target, data source policy 후 한번만 평가. Online update는 성숙된 과거 정보와 사전 명세대로 허용, test 결과를 보고 재튜닝하지 않는다.

상태: 실행 | 2024-12-19 이후는 읽는 즉시 잘라낸다. 잠금 시험은 하지 않았다

### RB-SPEC-§9.1-03
> Inner selection은 최소 3개 적법 past blocks, 동일 trial budget(초기 3~10 fixed configs), 여러 seed. Normalized error:

상태: 변경 | 시드 1개(DEVIATIONS.md). 과거 구간 3개 이상, 단계마다 9개 설정

### RB-SPEC-§9.1-04
> $$
> q_{k,h}=\frac{\sum_{t\in V_k}(y_{t,h}-\hat\mu_{t,h})^2}{\sum_{t\in V_k}(y_{t,h}-m_{t,h})^2},
> \quad J_h=\bar q_h+\alpha\widehat{\mathrm{SE}}_{\mathrm{block}}(\bar q_h).
> $$

상태: 실행 | hr/core.py, rb/stages.py `accept`

### RB-SPEC-§9.1-05
> \(\alpha=0/1\) 사전 고정 comparator; uncertainty penalty heuristic. 동등 candidates는 one-standard-error 스타일로 simpler config. Family, lookback, pair count, Bayesian hyperparameters를 모두 동시에 탐색하지 않는다. 128개 이전 조합 및 반복 조회에 따른 선택 편향은 locked test 및 pre-registered primary로 관리.

상태: 실행 | hr/core.py, rb/stages.py `accept`


## §9.2

### RB-SPEC-§9.2-01
> $$
> R^2_{\mathrm{OOS},h}=1-\frac{\sum_t(y_{t,h}-\hat\mu_{t,h})^2}
> {\sum_t(y_{t,h}-m_{t,h})^2},
> \quad
> R^2_{\mathrm{inc},h}=1-\frac{\mathrm{SSE}(\mathrm{candidate})}{\mathrm{SSE}(\mathrm{accepted\ base})}.
> $$

상태: 실행 | rb/evaluate.py, stdf/report.py `score`

### RB-SPEC-§9.2-02
> 1일 CC primary, 5/20일 secondary, 60/120일 exploratory. 모델 선택/여러 family 비교는 confirmatory/exploratory 사전 구분 또는 Holm 보정. 동일 origin paired loss differential, HAC/paired moving-block bootstrap; h 이상 block initial sensitivity 및 실제 loss autocorrelation 반영. Nested regression Clark-West는 가정 충족 시 보조(실현 MSE 개선을 대체하지 않음). 전체 17 windows 포함 primary, 사후 2007~2011/2011년 이후 비교는 robustness. Panel date block synchronous resample. Raw vs calibrated prediction과 활성화 비율, RMSE, MAE, slope, correlation, sign precision/recall, worst fold, feature coverage 및 drift를 함께 보고. 현 R0의 +1.02%는 1.02%p 수익이 아니라 MSE ratio 개선. HR-CHIN의 +0.008%p는 +0.008% 절대 수익이 아니다.

상태: 실행 | rb/evaluate.py, stdf/report.py `score`


## §9.3

### RB-SPEC-§9.3-01
> 통계적 예측 성능과 투자 정책의 성능은 별개. 사용자가 요청한 것은 방법론 검증이며 실계좌 매매를 수행하지 않는다. 기존 보고서 0.15% 편도 비용 및 거래시점 불일치 주의. 실행 가능 interval/동일 benchmark dates, 수익 계산·세금·배당·슬리피지·미체결 가정 명시. Backtest 조건을 성과에 맞춰 반복 최적화하지 않는다. STDF-Net의 close/preopen/OO 타깃 비교는 별도 track.

상태: 실행 | 세금과 배당은 넣지 않았다(사용자 지시). 다음날 시가 체결, 슬리피지와 미체결은 따로 계산

### RB-SPEC-§9.3-02
> RTX 4070 Ti 12GB. CPU로 R0, explicit pair Ridge, Gaussian conditional posterior(수십~수백 coefficients) 진단 우선. q features posterior Cholesky 약 O(nq²+q³), memory q². Raw pair design O(Bq) memory/compute. Pair cap 40~80 columns initial. VI/NUTS는 hierarchical posterior가 필요한 경우만 소규모 비교; 다수 neural posterior sampling 기본 금지. GPU는 선택적 MLP/CHIN/attention. Full nested wall-clock, peak CPU/GPU memory, p50/p95/p99, daily refresh, missing/fallback rate 측정. 실제 자원 소비/성능은 미실측.

상태: 실행 | 시간과 메모리는 `manifest.json`의 resources. 지연 시간의 p50/p95/p99는 같은 형태의 선형 예측으로 잰 `experiments/stdf_net/manifest.json`에 있다


## §10

### RB-SPEC-§10-01
> 모듈:

상태: 전제

### RB-SPEC-§10-02
> - data/pit_calendar, data/corrected_snapshot, data/asof, data/universe

상태: 실행 | 기존 data/calendar.py, stdf/snapshot.py, stdf/data.py를 쓴다

### RB-SPEC-§10-03
> - features/relative, features/lag, features/dependence, features/shock, features/feature_bank

상태: 실행 | rb/bank.py 한 파일

### RB-SPEC-§10-04
> - features/pair_dictionary (canonical pair + typed lag/window)

상태: 실행 | rb/pairs.py

### RB-SPEC-§10-05
> - models/r0, models/explicit_pair_ridge, models/hr_chin, models/bayes_interaction

상태: 실행 | stdf/models.py `r0`, rb/stages.py, hr/neural.py, rb/bayes.py

### RB-SPEC-§10-06
> - selection/purged, calibration/oof, experiments/synthetic, evaluation/paired, serving/fallback

상태: 실행 | hr/core.py, rb/synthetic.py, rb/evaluate.py. 채택한 모델이 없으면 serving은 만들지 않는다

### RB-SPEC-§10-07
> 모든 output 신규 rb_hr_chin prefix, HR-CHIN/RA-TCHIN 및 STDF-Net 파일을 덮어쓰지 않는다. Experiment manifest: data_snapshot/output hash, origin/cutoff/target_id/horizon, train_date/label_end range, group mask/age coverage, feature schema, pair dictionary, prior specification, seed, hyperparameter trial, stage model, raw/calibrated prediction, beta/gamma posterior stats, lambda, fallback, fit/inference resource. Feature transform lineage includes underlying source timestamps. 운영은 실제 주문 없이 immutable shadow prediction 저장.

상태: 실행 | experiments/rb_hr_chin/. 매일 저장은 채택한 모델에만 한다


## §10.1

### RB-SPEC-§10.1-01
> 전제: target 거래일 grid의 *PIT aligned history* [n,p]에서 feature source timestamp 검증을 이미 완료. lag는 **aligned row offset**(원천 세션 lag 아님). 누락 row 제거, 음수 lag indexing, 미래 데이터 사용 금지. 0은 latest available aligned row. 다른 원천 lag 정의를 쓰려면 원천 calendar에서 계산 후 as-of align.

상태: 실행 | rb/pairs.py에 예제 그대로 사용

### RB-SPEC-§10.1-02
> ~~~python
> from __future__ import annotations
> import numpy as np
> from numpy.typing import NDArray
>
> Float = NDArray[np.float64]
> Int = NDArray[np.int64]
>
> def lag_dyads(x: Float, spec: Int) -> Float:
>     """O(n*q). spec=[q,4]: j, k, lag_a, lag_b. NaN remains missing."""
>     if x.ndim != 2 or spec.ndim != 2 or spec.shape[1] != 4:
>         raise ValueError("Invalid history or lag dictionary")
>     j, k, a, b = spec.T
>     n, p = x.shape
>     if np.any((j < 0) | (j >= p) | (k < 0) | (k >= p)
>               | (a < 0) | (b < 0)):
>         raise ValueError("Invalid column or future lag")
>     if n == 0:
>         return np.empty((0, spec.shape[0]), dtype=np.float64)
>     t = np.arange(n)[:, None]
>     ia, ib = t - a[None, :], t - b[None, :]
>     valid = (ia >= 0) & (ib >= 0)
>     xa = x[np.maximum(ia, 0), j[None, :]]
>     xb = x[np.maximum(ib, 0), k[None, :]]
>     return np.where(valid & np.isfinite(xa) & np.isfinite(xb),
>                     xa * xb, np.nan)
> ~~~

상태: 실행 | rb/pairs.py에 예제 그대로 사용

### RB-SPEC-§10.1-03
> 이 예제는 제품 생성 핵심이다. 출처 timestamp, validity, capped age, fit-only scaling/centering, dictionary uniqueness 및 source-group provenance는 production pipeline에서 추가. invalid product를 무조건 0으로 코딩하지 않는다. lag-grid가 아닌 window feature는 별도 rolling basis 구현 후 같은 규칙으로 곱한다.

상태: 실행 | rb/pairs.py에 예제 그대로 사용


## §10.2

### RB-SPEC-§10.2-01
> Z 및 residual e는 **train-only OOF lower-stage** 정보, finite scaled features. R diagonal variance(theta에 대한 조건부 고정). Prior precision SPD. 수치 안정적인 Cholesky; q가 작을 때 사용. 실제 hierarchical group scale posterior, 비정상성, serial dependence, delayed labels는 포함되지 않음.

상태: 실행 | rb/bayes.py에 예제 그대로 사용

### RB-SPEC-§10.2-02
> ~~~python
> def gaussian_posterior(
>     z: Float, error: Float, noise_var: Float,
>     prior_mean: Float, prior_precision: Float,
> ) -> tuple[Float, Float]:
>     """Exact Gaussian conditional posterior, returns mean and covariance."""
>     if z.ndim != 2:
>         raise ValueError("z must be [n,q]")
>     n, q = z.shape
>     if (error.shape != (n,) or noise_var.shape != (n,)
>             or prior_mean.shape != (q,) or prior_precision.shape != (q,q)):
>         raise ValueError("Invalid shapes")
>     if not all(np.isfinite(x).all() for x in
>                (z, error, noise_var, prior_mean, prior_precision)):
>         raise ValueError("Nonfinite posterior inputs")
>     if np.any(noise_var <= 0):
>         raise ValueError("Positive observation variances required")
>     if not np.allclose(prior_precision, prior_precision.T):
>         raise ValueError("Prior precision not symmetric")
>     np.linalg.cholesky(prior_precision)
>     w = 1.0 / noise_var
>     precision = prior_precision + z.T @ (w[:, None] * z)
>     rhs = prior_precision @ prior_mean + z.T @ (w * error)
>     chol = np.linalg.cholesky(precision)
>     mean = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
>     inv_chol = np.linalg.solve(chol, np.eye(q))
>     cov = inv_chol.T @ inv_chol
>     return mean, (cov + cov.T) / 2.0
> ~~~

상태: 실행 | rb/bayes.py에 예제 그대로 사용

### RB-SPEC-§10.2-03
> 임의의 ordered lag group에 대한 SPD precision \(\tau^{-2}(I+\kappa D^\top D)\) 구축 후 block diagonal prior precision을 전달. Gaussian posterior와 동일 penalty Ridge를 단위 테스트한다. Multi-asset source posterior를 전달하는 경우 hyperprior, covariance discount, data deduplication 및 source/target cutoff 검증 필요.

상태: 실행 | rb/bayes.py에 예제 그대로 사용


## §10.3

### RB-SPEC-§10.3-01
> - known matrix의 lag-dyad product, 최초 lag만큼 NaN, missing propagation, negative/future lag error, dtype/empty grid;

상태: 실행 | tests/unit/tchin/test_rb.py

### RB-SPEC-§10.3-02
> - PIT future event mutation, US/KR 휴장 및 stale quote, source available_ts monotonicity, price corporate action consistency;

상태: 실행 | tests/unit/tchin/test_rb.py

### RB-SPEC-§10.3-03
> - R0 14 features exact reproduction, product canonical dictionary/duplicate check, same target and origin set;

상태: 실행 | tests/unit/tchin/test_rb.py

### RB-SPEC-§10.3-04
> - OOF residual provenance, label maturity, nested scaler fit or prior training range pass;

상태: 실행 | tests/unit/tchin/test_rb.py

### RB-SPEC-§10.3-05
> - Bayesian posterior vs Ridge closed-form, covariance PSD, predictive variance nonnegative, no duplicated likelihood;

상태: 실행 | tests/unit/tchin/test_rb.py

### RB-SPEC-§10.3-06
> - lambda=0 exact fallback, main/pair ledger sum, relation reconstruction after perturbation;

상태: 실행 | tests/unit/tchin/test_rb.py

### RB-SPEC-§10.3-07
> - known alternate lag/static/regime positive control, null, stationarity/drift, seed stability.

상태: 변경 | 시드 안정성은 재지 않는다(DEVIATIONS.md). 나머지는 합성시험에 있다


## §11

### RB-SPEC-§11-01
> 1. Corrected snapshot D0와 기존 R0 성능 재현, same-origin leakage audit 통과.

상태: 실행 | STDF-Net의 D0와 test_rb.py

### RB-SPEC-§11-02
> 2. E1~E4 중 family가 raw-R0 대비 incremental predictive loss를 낮추는지 확인. 유의미한 차이 없으면 E5가 모든 장식을 포함하지 않음.

상태: 실행 | rb/evaluate.py `decide`

### RB-SPEC-§11-03
> 3. H4/H5 관련 synthetic signal에서 direct/basis/pair가 회수 및 null gate를 통과할 경우에만 해당 interaction 확대.

상태: 실행 | rb/evaluate.py `decide`

### RB-SPEC-§11-04
> 4. E5-P vs E6에서 동일 정보·pair budget 대비 추가 성능이 확인되지 않으면 complex HR-CHIN 불채택. E7은 identical Ridge equivalence 제외한 structured prior의 추가 성과를 확인.

상태: 실행 | rb/evaluate.py `decide`

### RB-SPEC-§11-05
> 5. Bayesian posterior가 확률 calibration을 개선하더라도 primary mean OOS MSE의 우위와 혼동하지 않는다.

상태: 실행 | rb/evaluate.py `decide`

### RB-SPEC-§11-06
> 6. 1일 primary 및 기존 horizon별 uncertainty 별도, long horizon 결과로 primary 실패 상쇄 금지.

상태: 실행 | rb/evaluate.py `decide`

### RB-SPEC-§11-07
> 7. 잠금 테스트 이전 전체 선택/튜닝/정보 cutoff/feature dictionary frozen. 개선 미확인 시 raw R0 또는 historical mean 유지. Negative result를 그대로 보고한다.

상태: 실행 | 규칙은 결과를 보기 전에 configs/rb_hr_chin.yaml에 고정

### RB-SPEC-§11-08
> **첫 실행 권고:** D0 → E0 → 가족별 E1~E4 → E5/E5-P 및 H4/H5 합성 확인 → E6 → E7-0/1. 신규 외부 정보원과 panel hierarchy는 별도 축. 한 번에 모든 변수를 바꾸거나 Transformer를 더 깊게 만들지 않는다.

상태: 실행 | rb/evaluate.py `decide`


## §12

### RB-SPEC-§12-01
> 1. 내부 자료. 모델링 진행 보고서(S0, 2026-12-25); RA-TCHIN 성능 원인 분석; RA-TCHIN v2.1 및 HR-CHIN v1.0 개발 명세; STDF-Net v1.0 개발 명세(비교 트랙).

상태: 전제 | 참고문헌

### RB-SPEC-§12-02
> 2. Hong, H., Torous, W., & Valkanov, R. (2007). Do industries lead stock markets? Journal of Financial Economics, 83(2), 367–396. https://doi.org/10.1016/j.jfineco.2005.09.010

상태: 전제 | 참고문헌

### RB-SPEC-§12-03
> 3. Lo, A. W., & MacKinlay, A. C. (1990). When are contrarian profits due to stock market overreaction? Review of Financial Studies, 3(2), 175–206. https://www.nber.org/papers/w2977

상태: 전제 | 참고문헌

### RB-SPEC-§12-04
> 4. Si, Y., Nadarajah, S., & Chen, Y. (2026). When “overnight” is not simultaneous: Turning cross index overnight returns into feasible forecasts of morning gaps. Borsa Istanbul Review. https://doi.org/10.1016/j.bir.2026.100871 (cross-market 시간 정합의 관련 연구, 선택 시장의 예측 개선 관찰; 개별 종목 CC 결과를 보장하지 않음.)

상태: 전제 | 참고문헌

### RB-SPEC-§12-05
> 5. Avramov, D. (2002). Stock Return Predictability and Model Uncertainty. Journal of Financial Economics, 64(3), 423–458. https://doi.org/10.1016/S0304-405X(02)00131-9

상태: 전제 | 참고문헌

### RB-SPEC-§12-06
> 6. Cawley, G. C., & Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. JMLR, 11, 2079–2107. https://jmlr.csail.mit.edu/papers/v11/cawley10a.html

상태: 전제 | 참고문헌

### RB-SPEC-§12-07
> 7. Campbell, J. Y., & Thompson, S. B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? Review of Financial Studies. https://doi.org/10.1093/rfs/hhm055

상태: 전제 | 참고문헌

### RB-SPEC-§12-08
> 8. Lengerich, B. et al. (2020). Purifying Interaction Effects with the Functional ANOVA: An Efficient Algorithm for Recovering Identifiable Additive Models. AISTATS. https://proceedings.mlr.press/v108/lengerich20a.html

상태: 전제 | 참고문헌

### RB-SPEC-§12-09
> 제안 아키텍처와 Gaussian example은 구현 및 실험의 출발점이다. 학계에서 최초로 제안된 조합이라고 단정하지 않으며 학습 및 신규 실제·합성 결과는 후속 실험에서만 보고한다.

상태: 전제


## 논문에만 있는 요구

### RB-PAPER-§8.1-01
> 신호 세기 0/1/3/10%, 4~8개 seed를 초기 후보로 두며, 동일 noise와 split으로 비교한다.

상태: 변경 | 시드 1개(DEVIATIONS.md). 신호 세기와 나머지는 원문대로

### RB-PAPER-§8.1-02
> 신호 회수율, out-of-sample 예측력, 올바른 lag 및 부호 회수율, null에서의 허위 활성화를 함께 기록한다.

상태: 실행 | `experiments/rb_hr_chin_synthetic/results.csv`

### RB-PAPER-§9-01
> 참조 예측은 각 origin에서 가용한 과거 평균 또는 동일 표본 R0로 정의하며 두 기준을 모두 보고한다.

상태: 실행 | `results.csv`의 r2, r2_inc_r0
