# STDF-Net v1.0 요구사항 목록 (REQUIREMENTS_STDF)

명세의 문장·항목·표·수식을 원문 그대로 옮기고 처리 상태를 적은 목록이다. 원문과 다르면 원문이 우선한다.

- `STDF-SPEC`: `STDF-Net_v1.0_개발및실험명세.md`
- `STDF-PAPER`: `STDF-Net_v1.0_논문초안.pdf`. 명세보다 구체적으로 요구하는 항목만 맨 아래에 옮겼다.
- 상태: 전제(설명·인용), 실행(코드와 결과가 있음), 조건 미충족으로 보류(원문이 정한 조건을 만족하지 못함), 보류(후속·선택·권장 항목),
  변경(`DEVIATIONS.md`에 기록).
- 코드 경로는 `src/tchin/` 기준이다. 결과 파일은 `experiments/stdf_net/`, 해석은 `docs/research/s0/stdf_net_results.md`에 있다.


## §0

### STDF-SPEC-§0-01
> **Session-aware Temporal Dynamic Factor Network**  
> 2026-12-26 | 독립 연구 후보 | 구현·검증 계획

상태: 전제

### STDF-SPEC-§0-02
> > 결론: STDF-Net은 T-CHIN, RA-TCHIN, HR-CHIN의 단순한 버전 변경이 아니다. 주가 예측 문제를 거래 세션과 정보 집합으로 재정의하고, 시장 공통 움직임과 종목 고유 움직임을 분리하며 시간 가변 선형 관계와 cross-asset lead-lag를 결합하는 새로운 연구 방향이다. 각 구성요소는 선행연구에 존재하며 결합의 학술적 신규성과 예측력은 실증해야 한다. 기존 CHIN은 성공할 경우 선택적으로 추가하는 잔차 모듈일 뿐, 필수 구성요소가 아니다. LightGBM 교사, 지식 증류, pseudo-label, 교사 representation 모사는 전부 배제한다. 이 문서는 연구 설계이며 새 STDF-Net 실험 성과를 보고하지 않는다.

상태: 전제 | 다른 모델을 흉내 내는 학습(증류, pseudo-label)은 코드 어디에도 없다


## §1.1

### STDF-SPEC-§1.1-01
> 출처: 내부 「모델링 진행 보고서 (S0, 2026-12-25)」와 RA-TCHIN/HR-CHIN 기존 명세. 수치와 관찰은 보고서에 기재된 결과를 인용하며 본 문서를 만들면서 원본 저장소의 예측값·학습 로그·데이터를 재실행하지 않았다. 개발 평가 기간은 2007-10-05~2024-12-18(17구간, 4,220개 1일 origin); 2024-12-19 이후는 잠금 테스트로 유지되었다.

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-02
> | 모델 | 기존 1일 OOS R² vs history mean | 해석 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-03
> | R0 (14개 값, 선형 잔차) | +1.02% | 단기 신호의 잠정적 근거 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-04
> | R0 + 비선형 + 변수 쌍 (HR-CHIN) | +1.09% | R0 대비 실질적 추가 기여 미확인 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-05
> | HR-CHIN H1 | +0.36% | 비선형 확장 효과 불안정 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-06
> | Elastic Net | +0.17% | 약한 신호 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-07
> | RA-TCHIN R1-희소 | 0.00% | 보정 0, 기준선 복귀 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-08
> | T-CHIN P1/P2/P3 | −1.07% / −1.40% / −1.73% | 다수 상호작용 구조 열위 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-09
> | TCN | −1.10% | 시계열 신경망 열위 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-10
> | XGBoost / LightGBM | −1.98% / −3.64% | 트리 benchmark 열위 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-11
> | iTransformer / TimeXer | −8.52% / −9.94% | Transformer 확대 근거 부족 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-12
> R0는 삼성전자 최근 5일 일별 수익률 및 5/20일 수익률·변동성, KOSPI 및 필라델피아 반도체 지수의 1/5/20일 수익률 등 3계열의 14값을 사용한다. 다종목 P1의 50종목 모델은 삼성전자 OOS R² −0.69%(단일 P1 −1.07%)로 개선됐지만 기준선을 넘지 못했다. 다종목 pair의 3% 합성 신호 회수율 86%가 관찰됐으나 실제 추가 R² +0.008%p(p=0.60), H4/H5 합성 회수율 13.9%/14.7%였다. 지정된 20개 pair에서 추가 신호를 확인하지 못했을 뿐 모든 상호작용을 부정하는 것은 아니다. Lag/국면 설계는 표현·추정 실패부터 해결해야 한다.

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-13
> | R0 평가 기간 | 표본 | OOS R² | 95% 구간 |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-14
> | 2007-10~2011-10 | 1,000 | +2.31% | +0.73~+4.16% |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-15
> | 2011-10~2024-12 | 3,220 | +0.27% | −0.62~+1.08% |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-16
> | 전체 | 4,220 | +1.02% | +0.23~+1.93% |

상태: 전제 | 기존 결과 재인용

### STDF-SPEC-§1.1-17
> 분할 시점은 결과를 본 뒤 선정했다. 전체 신뢰구간도 반복적으로 조회한 개발 구간과 모델 선택을 고려하면 독립적 확증 근거가 아니다. 60/120일은 비중첩 타깃 69/34개(엄밀한 ESS 아님). 128개 매매 조합을 반복 검토했으므로 추가 탐색 과적합을 특히 경계한다.

상태: 전제 | 기존 결과 재인용


## §1.2

### STDF-SPEC-§1.2-01
> | R0 보정 예측 1%p에 대한 실현 수익률 회귀계수 | 전체 | 95% 구간 | 2011-10 이후 |

상태: 전제 | 기존 결과 재인용. 정정 자료로 다시 잰 값은 `d1_session_slopes.csv`

### STDF-SPEC-§1.2-02
> | 오늘 종가 → 다음날 종가 | 0.96%p | 0.58~1.38 | 0.63%p |

상태: 전제 | 기존 결과 재인용. 정정 자료로 다시 잰 값은 `d1_session_slopes.csv`

### STDF-SPEC-§1.2-03
> | 오늘 종가 → 다음날 시가 | 0.33%p | 0.06~0.61 | 0.34%p |

상태: 전제 | 기존 결과 재인용. 정정 자료로 다시 잰 값은 `d1_session_slopes.csv`

### STDF-SPEC-§1.2-04
> | 다음날 시가 → 다음날 종가 | 0.62%p | 0.29~1.03 | 0.28%p |

상태: 전제 | 기존 결과 재인용. 정정 자료로 다시 잰 값은 `d1_session_slopes.csv`

### STDF-SPEC-§1.2-05
> | 다음날 시가 → 그다음 시가 | 0.78%p | 0.36~1.29 | 0.48%p |

상태: 전제 | 기존 결과 재인용. 정정 자료로 다시 잰 값은 `d1_session_slopes.csv`

### STDF-SPEC-§1.2-06
> 0.33/0.96은 전체 기간 close-to-close 회귀계수 중 장외 성분의 약 34%라는 근사이다(표의 합계 차이는 반올림). 예측 성공의 확률, 손실된 실제 PnL 비율, 모든 투자자가 장외 수익을 취할 수 없다는 의미가 아니다. 이미 보유한 포지션은 overnight 노출을 갖는다. 새 시그널에 의한 포지션 변경 시점이 문제다.

상태: 전제 | 기존 결과 재인용. 정정 자료로 다시 잰 값은 `d1_session_slopes.csv`

### STDF-SPEC-§1.2-07
> R0 비용 없는 가상 금액 1억6,423만원, 0.15% 편도 비용 반영 1,885만원, 보유 7,253만원(2024-06-25 종료). ±0.30% 변경 규칙의 2024-12-18 종료 결과 6,499만원 vs 보유 4,868만원, 연 초과수익 +1.7%, 95% 구간 −5.6~+9.2%. 종료일이 다르므로 금액 직접 비교 금지. 이는 경제적 우위를 확증하지 못한다.

상태: 전제 | 기존 결과 재인용. 정정 자료로 다시 잰 값은 `d1_session_slopes.csv`


## §1.3

### STDF-SPEC-§1.3-01
> | 기존 CHIN 계열 | STDF-Net |

상태: 전제

### STDF-SPEC-§1.3-02
> | 하나의 origin에서 누적 수익률 직접 예측 | 세션별 타깃과 실제 정보 cutoff 분리 |

상태: 전제

### STDF-SPEC-§1.3-03
> | 변수 간 비선형 곱과 contextual gate가 핵심 | market/sector factor + 종목 고유 신호를 분해 |

상태: 전제

### STDF-SPEC-§1.3-04
> | 고정 또는 국면 gate 기반 파라미터 | 작은 시간 가변 회귀 상태와 명시적 lag |

상태: 전제

### STDF-SPEC-§1.3-05
> | 다종목 확장으로 학습 표본 증가 | 공통 요인을 날짜 단위로 한 번 추정 + partial pooling |

상태: 전제

### STDF-SPEC-§1.3-06
> | attention, loop, 저랭크 interaction을 점진 추가 | 선형 단위시험 우선, 비선형은 증거 있을 때만 |

상태: 전제

### STDF-SPEC-§1.3-07
> | forecast 성능 중심 | 같은 목표의 정확도와 가능한 실제 체결 구간을 분리 평가 |

상태: 전제

### STDF-SPEC-§1.3-08
> **가설**: 세션에 따라 다른 정보 전달 과정, 공통 요인과 잔차, 동적 계수의 분리가 추정 분산과 target mismatch를 낮출 수 있다. 이는 보장된 사실이 아니라 검증 대상이다. 과거에 약한 신호가 관찰되었다고 미래 수익률이 예측 가능하다는 결론을 내리지 않는다.

상태: 전제


## §2.1

### STDF-SPEC-§2.1-01
> 한국 거래일 t, 자산 i의 시가 $O_{i,t}$, 종가 $C_{i,t}$, log price $o_{i,t},c_{i,t}$를 정의한다. O/C는 기업행사·배당 정의가 동일한 가격 체계에서 생성하고 raw OHLC와 조정계열을 혼용하지 않는다. 입력은 최근 L거래일 history $X_{i,t}\in\mathbb R^{L\times F}$, availability mask, age, 공통 market features. 날짜가 아닌 timestamp로 정렬한다.

상태: 실행 | stdf/data.py `session_targets`

### STDF-SPEC-§2.1-02
> $$
> y^N_{i,t+1}=o_{i,t+1}-c_{i,t},\quad
> y^D_{i,t+1}=c_{i,t+1}-o_{i,t+1},
> $$

상태: 실행 | stdf/data.py `session_targets`

### STDF-SPEC-§2.1-03
> $$
> y^{CC}_{i,t+1}=y^N_{i,t+1}+y^D_{i,t+1},\quad
> y^{OO}_{i,t+1:t+2}=o_{i,t+2}-o_{i,t+1}.
> $$

상태: 실행 | stdf/data.py `session_targets`

### STDF-SPEC-§2.1-04
> N = overnight, D = intraday, CC = close-to-close, OO = 다음 시가→그다음 시가. 동일 조정/가격 정의에서 CC의 항등식이 성립한다. 다일 horizon h는 시작·종료 실제 세션에 맞춰 직접 누적 log return 정의; 1일 primary, 5/20일 secondary, 60/120일 exploratory. OO는 t+2 개장가 이전에 label maturity가 완료되지 않는다.

상태: 실행 | stdf/data.py `session_targets`


## §2.2

### STDF-SPEC-§2.2-01
> - $\mathcal F_t^C$: t 정규장 종가가 실제 확정·공표된 뒤의 정보(예: 정해둔 15:35 KST snapshot; 시간은 검증할 운영 가정이며 역사적 거래시간에 고정 적용하지 않음). t 종가/거래량 이용 가능 여부 검사.

상태: 실행 | 거래일 t 일봉과 t 전날까지의 미국장만 쓴다. 과거의 실제 마감 시각은 날짜마다 확인하지 않았다

### STDF-SPEC-§2.2-02
> - $\mathcal F_{t+1}^P$: 다음 한국 거래일 개장 전 주문 cutoff의 정보. 한국장 마감 후 확정된 미국 주가/ETF/PHLX 지수, 환율 및 공표된 경제 이벤트 포함 가능. 미국 DST, 한국·미국 휴장, 관측 시각과 공개 시각을 구분. 예시는 08:20 KST 등으로 설정하되 데이터 feed 및 주문 제약 확인 후 고정한다.

상태: 실행 | 미국 반도체 지수, NVDA, MU, SMH, SOXX, S&P500, 나스닥100, VIX. 환율은 넣지 않았다: 가진 일봉이 08:20 이후에 끝나 원문의 cutoff를 어긴다. 경제 이벤트는 시점 자료가 없어 보류

### STDF-SPEC-§2.2-03
> - t+1 시가는 개장 전 이용 불가. 이를 모델에 넣어 예측한 뒤 t+1 시가 체결 가정 금지. 개장 후 모델은 실제 이후 거래 가능 가격부터 별도 타깃으로 정의한다.

상태: 실행 | 다음날 시가는 어떤 입력에도 없다

### STDF-SPEC-§2.2-04
> | Model ID | Information set | Label | 역할 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-05
> | C0 | close t | CC(t→t+1) | 기존 R0 재현 / primary 비교 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-06
> | C1-N | close t | N(t→t+1) | 장외 추정 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-07
> | C1-D | close t | D(t+1) | 장중 추정 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-08
> | C1-SUM | close t | C1-N + C1-D의 CC | 동일 정보의 분해 효과 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-09
> | P1-D | preopen t+1 | D(t+1) | 새 정보의 추가 가치 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-10
> | C2-OO | close t | OO(t+1→t+2) | 실제 시가 기반 목표 직접 학습 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-11
> | P2-OO (선택) | preopen t+1 | OO(t+1→t+2) | 사전 추가 데이터 효과 |

상태: 실행 | stdf/evaluate.py `fit_sessions`

### STDF-SPEC-§2.2-12
> C1-SUM과 C0는 동일 origin/information set/label로 직접 비교한다. P1-D와 C1-D는 같은 target, 다른 information set을 비교해 신규 정보 가치를 분리한다. 서로 다른 cutoff의 예측값을 그대로 더한 것을 close-t forecast라고 기록하지 않는다. Preopen 시점에 CC를 갱신하려면 그 시점에서 N 및 D 둘 다 다시 조건화한다. C2-OO는 예측 horizon/label이 달라 기존 CC 모델 R²와 직접 비교하지 않는다.

상태: 실행 | 결과표에서 정보 시점이 다른 예측을 섞지 않는다


## §2.3

### STDF-SPEC-§2.3-01
> 보고서의 매매 시점을 맞추려는 제안은 연구용 backtest 가정이다. KRX 공식 안내상 현재 장후 시간외 종가 거래는 15:40~16:00이며 당일 종가를 이용하지만, time priority에 따른 실제 체결은 반대 주문과 수량에 의존한다. 2007~2024 기간 내 규정·거래시간·시장 접근성의 역사적 변화를 별도 확인하고 현행 제도를 과거에 소급하지 않는다. OHLC뿐인 경우 모든 주문이 종가에 체결되는 가정은 idealized upper-bound scenario로 표기하고 미체결/부분체결·slippage 민감도를 넣는다. 실 주문 금지. R0 threshold 정책 재현은 고정된 연구 규칙이며 수익을 보장하지 않는다.

상태: 실행 | 다음날 시가 체결을 기본으로 하고 슬리피지와 미체결 20%를 따로 계산. 과거 거래시간 제도의 날짜별 확인은 보류. 장후 종가 매매는 `r0_after_hours_results.md`


## §3

### STDF-SPEC-§3-01
> 원본 보고서: 2000-01-04 이후 6,159일, 삼성전자/하이닉스 시가 누락 32일, 2023년 1~2월 거래량 오류, 네이버와 종가 차이 196일. R² 영향 최대 0.08%p로 보고됐으나 수정 데이터 재학습 미수행. 0.08%p는 HR-CHIN과 R0의 차이와 같은 크기이므로 무시하지 않는다. panel_v2(누락일 보완)도 미학습이다.

상태: 전제

### STDF-SPEC-§3-02
> **Stage 0**: 기존 결과 재현 → 정정 snapshot 재생성 → 동일 origins에서 R0 및 주요 baseline 단일 재학습. 수정 전후 차이와 제외 origin 목록 저장. 추가적인 결측을 수익률 0으로 코딩하지 않는다. 가격 데이터의 경제적 정의(가격 수익률 vs total return, split, dividend) 및 OHLC adjustment 확인. 미래 corporate action 정보가 과거 feature를 바꾸지 않도록 PIT reconstruction. 원자재 음수 가격은 log-return을 강제하지 않는다.

상태: 실행 | s0_v4에서 R0 재현(차이 0), s0_v5 재생성(stdf/snapshot.py), 같은 날짜 비교 `d0_snapshot_effect.csv`, 제외 날짜 목록 `manifest.json`. 배당은 가격에 포함하지 않는다

### STDF-SPEC-§3-03
> 스키마(Parquet 권장):

상태: 보류 | 권장 형식. 기존 스냅샷 형식(날짜, 값, mask, age)을 그대로 쓴다

### STDF-SPEC-§3-04
> - asset_id, market, session_id, exchange_tz, trade_date, open_ts, close_ts, order_cutoff_ts, observed_ts, available_ts, ingested_ts, raw_o/c/v, adjustment_id

상태: 보류 | 위와 같음. 관측·이용 시각은 원자료 저장소에 있고 스냅샷에는 날짜로 정렬된 값만 있다

### STDF-SPEC-§3-05
> - origin_ts, information_set_id, feature_name, value, mask, age, source_vintage, data_snapshot_hash

상태: 보류 | 위와 같음. 정보 집합과 자료 해시는 `predictions.parquet`과 `manifest.json`에 있다

### STDF-SPEC-§3-06
> - target_id(N/D/CC/OO), label_start_ts, label_end_ts, y, source_version

상태: 보류 | 위와 같음. target_id는 `predictions.parquet`에 있다

### STDF-SPEC-§3-07
> - universe_id, asset membership_start/end, sector membership, liquidity filter rule, delisting status

상태: 보류 | 위와 같음. 연도별 종목 목록과 상장폐지는 panel_v2에 있다

### STDF-SPEC-§3-08
> as-of join 조건: source available_ts <= forecast cutoff_ts. 타임존 UTC 저장 + exchange calendar mapping. forward fill은 age·source session을 함께 저장. 거시 공표 vintage 사용. 미래 입력 변조에 예측 불변, US close timestamp shift 테스트, trading day offset, OHLC 일관성, same-origin prediction 정렬, corporate action consistency. 실거래일 달력을 먼저 grid로 구성, 누락 row를 통째로 drop한 뒤 shift해서 horizon이 틀어지는 오류 방지.

상태: 실행 | 이후 자료를 바꿔도 예측이 그대로인지 시험한다(test_stdf.py). 경제지표 vintage는 쓰는 지표가 없어 해당 없음


## §4

### STDF-SPEC-§4-01
> 기존 R0의 14개 direct feature를 최소 baseline으로 한다. 첫 실험은 기존 lookback, 22/33 groups, 데이터 및 horizon 정의를 바꾸지 않고 세션 target만 검증. 시장 관련 변수의 history를 각 거래소 실제 시각 기준 lag로 구성한다.

상태: 실행 | 코드의 입력은 15개다(하루 수익률 5, 5·20일 수익률과 변동성 4, 업종 3, 시장 3). 원문의 14개는 기존 보고서의 표기 오류로 보인다

### STDF-SPEC-§4-02
> 후속 후보:

상태: 전제

### STDF-SPEC-§4-03
> - target/peer/industry의 최근 1/5/20일 log return, 5/20일 volatility, 거래량 충격;

상태: 보류 | 후속 후보. 업종 상대값과 거래량 충격은 추가하지 않았다. 다른 계열의 과거 수익률은 L0에 들어 있다

### STDF-SPEC-§4-04
> - session별 최근 N/D returns, overnight reversal, intraday persistence;

상태: 보류 | 후속 후보

### STDF-SPEC-§4-05
> - preopen delta: close t 이후 새로 확정된 미국 반도체 지수·NVDA·ETF·FX. 발표/공시가 실제 cutoff 전이면 선택적 event indicator;

상태: 실행 | 환율과 이벤트는 2.2-02와 같은 이유로 제외

### STDF-SPEC-§4-06
> - market/sector-relative return, rolling exposure, 시장 변동성 regime;

상태: 보류 | 후속 후보. 과거 노출도만 F0/F1에서 쓴다

### STDF-SPEC-§4-07
> - 60/120거래일의 시장 context는 저차 통계만. 전체 history attention은 initial candidate 아님.

상태: 실행 | L=120 대조와 1/5/20일 요약만 쓰고 attention은 없다

### STDF-SPEC-§4-08
> $$
> z^s_{i,t}=\phi_s(X_{i,t},M_{i,t},A_{i,t},c_t),\qquad s\in\{N,D,OO\}.
> $$

상태: 실행

### STDF-SPEC-§4-09
> $\phi_s$는 처음에는 train-fitted 표준화 및 exact lag extraction, 이후 공유 lag basis. 가능한 데이터의 incremental value를 평가하기 전에 variable importance, 라그 순위, 유의성의 과잉 해석을 금지. P1-D 신규 정보가 추가되면 C1-D도 동일 기간·날짜에서 비교. 확대 데이터로 변화한 평가 origin을 동일 intersection에서 검증.

상태: 실행


## §5.1

### STDF-SPEC-§5.1-01
> 원시 lag 행렬을 전부 독립 회귀계수로 추정하는 대신 소수의 고정 basis를 사용한다.

상태: 실행 | stdf/models.py

### STDF-SPEC-§5.1-02
> $$
> y^s_{i,t+1}=m^s_{i,t}+
> \sum_{j=1}^{p}\sum_{\ell=0}^{L-1}\beta^s_{ij,\ell}x^s_{j,t-\ell}+\epsilon^s_{i,t+1},
> \qquad
> \beta^s_{ij,\ell}=\sum_{k=1}^{K}a^s_{ij,k}B_k(\ell).
> $$

상태: 실행 | stdf/models.py

### STDF-SPEC-§5.1-03
> $$
> u^s_{j,t,k}=\frac{\sum_{\ell}B_k(\ell)M_{j,t-\ell}x_{j,t-\ell}}
> {\varepsilon+\sum_{\ell}|B_k(\ell)|M_{j,t-\ell}},
> \quad \ell^s_{i,t}=\sum_{j,k}a^s_{ij,k}u^s_{j,t,k}.
> $$

상태: 실행 | stdf/models.py

### STDF-SPEC-§5.1-04
> basis 예시: lag0/1 exact, 2~5, 6~20, 21~60 non-overlap 평균, exponential half-life 5/20/60 중 소수 대조. normalization이 sum/mean 단위를 변경하므로 train-only standardization 및 exact return shortcut을 유지한다. K=3~6 초기, L=20/60/120은 follow-up 한 축씩. R0→fixed distributed lag Ridge→저랭크/학습 basis 순서. Lag별 coefficient의 곡선은 smoothness penalty로 제어할 수 있다.

상태: 실행 | L=60 기본, L=20·120과 지수 평균은 한 축씩 대조

### STDF-SPEC-§5.1-05
> $$
> \Omega(a)=\lambda_a\|a\|_F^2+\lambda_s\sum_{i,j}\|D_2(Ba_{ij})\|_2^2.
> $$

상태: 실행 | L1-smooth

### STDF-SPEC-§5.1-06
> D2는 lag 방향 second difference. 시간에 따른 effect sign을 강제하지 않는다. 재현 가능한 schema와 source feature availability가 확보되면 variable-specific lag 계수 공유/partial pooling을 시도. 과거 HR-CHIN H4 신호 회수율 13.9%였으므로 fixed basis의 oracle projection test와 direct planted lag Ridge부터 시작한다. "X의 과거 값이 Y를 예측한다"는 conditional association이며 구조적 인과성이 아니다.

상태: 실행 | 계수 공유와 부분풀링은 L0가 합성 기준에 못 미쳐 보류


## §6.1

### STDF-SPEC-§6.1-01
> 타깃과 동일 시간 구간에서 실현된 시장 및 업종 벤치마크 factor $\mathbf f^s_{t+1}\in\mathbb R^K$를 구성한다. 예: KOSPI 및 시점 정합 반도체 업종 지수/peer portfolio. USD/KRW 변동 등은 동일 구간 정합 가능한 경우 factor 또는 exogenous lag predictor. 미국장 주가처럼 시계가 다른 자료는 예측 설명변수에는 사용할 수 있지만 무조건 동시간 factor target에 혼합하지 않는다.

상태: 실행 | 시장(동일가중)과 반도체 두 종목. KOSPI는 시가가 없어 CC에서만 대조한다. 환율 요인은 쓰지 않았다

### STDF-SPEC-§6.1-02
> $$
> y^s_{i,t+1}=\boldsymbol\beta_{i,t}^{s\top}\mathbf f^s_{t+1}+
> a^s_{i,t+1},\quad
> a^s_{i,t+1}=g_{\theta_s}(z^s_{i,t})+\epsilon^s_{i,t+1}.
> $$

상태: 실행 | stdf/panel.py

### STDF-SPEC-§6.1-03
> $\beta_{i,t}^s$는 origin t cutoff 이전에 maturity가 완료된 asset-factor returns로 과거 rolling/expanding ridge 또는 filtered state-space를 이용해 추정한 exposure. OOF/historical training residual을 만들 때도 해당 origin의 past exposure만 사용한다. 동일 날짜 future factor는 residual label의 실현 구성에만 등장하고 **추론의 설명변수에 들어가지 않는다**. 시장/업종 factor의 중복은 과거 train에서 orthogonalize하거나 ridge로 통제. 업종 peer factor는 target i를 제외한 leave-one-out 구성 대조 및 공통 factor(동일 날짜 한 번 예측) 구분. factor 자체에 target이 포함되는 기계적 상관과 데이터 누수를 구분한다. 목표는 설명 가능한 분해, 아닐 경우 direct Ridge 유지.

상태: 실행 | 자기 종목을 뺀 요인(기본)과 포함한 요인(대조)


## §6.2

### STDF-SPEC-§6.2-01
> $$
> \hat{\mathbf f}^s_{t+1|t}=F_{\psi_s}(Z^s_{\mathrm{market},t}),\quad
> \hat a^s_{i,t+1|t}=G_{\theta_s}(z^s_{i,t},e_{i,t}),
> $$

상태: 실행 | stdf/panel.py

### STDF-SPEC-§6.2-02
> $$
> \hat y^s_{i,t+1|t}
> =\hat{\boldsymbol\beta}_{i,t}^{s\top}\hat{\mathbf f}^s_{t+1|t}
> +\hat a^s_{i,t+1|t}.
> $$

상태: 실행 | stdf/panel.py

### STDF-SPEC-§6.2-03
> F는 historical factor mean / Ridge / fixed lag 후보, G는 asset residual mean / pooled Ridge / partial pool Ridge. Factor label은 날짜·세션당 한 번 학습해 동일 시장 움직임을 N개 종목만큼 중복 가중하지 않는다. R0 모델이 학습하는 raw return을 같은 데이터로 독립 대조한다. 예측 factor가 실제 미래 factor와 다를 때 total return error는 factor forecast error + exposure estimation error + residual error로 결정되므로 residual만 잘 맞는다고 total return R²가 개선된다고 주장하지 않는다.

상태: 실행 | F는 과거평균과 ridge. 고정 시차 후보는 L0가 합성 기준에 못 미쳐 보류

### STDF-SPEC-§6.2-04
> $$
> \mathcal L = \sum_s w_s\left[
> \frac{1}{|\mathcal T_s|}\sum_t
> \|\mathbf f^s_{t+1}-F_{\psi_s}(Z_t)\|_{W_s}^2
> +\gamma_s\frac{1}{|\mathcal T_s|}\sum_t
> \frac{1}{|\mathcal A_{t,s}|}\sum_{i\in\mathcal A_{t,s}}
> \left(\frac{a^s_{i,t+1}-G_{\theta_s}(z_{i,t})}{\sigma_{i,s}}\right)^2
> \right]+\Omega.
> $$

상태: 실행 | stdf/panel.py

### STDF-SPEC-§6.2-05
> $W_s$는 train scale에 따른 factor weight, $\mathcal A_{t,s}$는 해당 날짜 eligible/matured assets, $\sigma_{i,s}$는 train robust scale 및 floor. 최초 분리 적합 이후 total-return validation loss로 후보 선택. Auxiliary factor/relative label은 실제 관측 자료에서 계산한 것이므로 distillation이나 teacher prediction이 아니다. 필요하면 direct total-return loss를 joint objective에 추가하되, factor/residual 각각의 의미가 흐려지지 않도록 ablation한다.

상태: 실행 | 분리 적합 뒤 전체 수익률 손실로 고른다. 공동 손실은 선택 사항이라 하지 않았다


## §6.3

### STDF-SPEC-§6.3-01
> $$
> G_{\theta_s}(z_{i,t},e_i)=a_{0,s}+a_{i,s}
> +(\boldsymbol\gamma_s+\boldsymbol b_{i,s})^\top z_{i,t},
> \quad
> \Omega_b=\rho_a\sum_i a_{i,s}^2+\rho_b\sum_i\|\boldsymbol b_{i,s}\|_2^2.
> $$

상태: 실행 | stdf/panel.py

### STDF-SPEC-§6.3-02
> 장기 이력이 부족한 자산은 공통 계수에 shrink. Bayesian 해석은 $b_{i,s}\sim N(0,\tau_b^2 I)$. 종목별 embedding은 별도 검증이 필요하며 cold-start는 shared path/metadata fallback. 20/50종목, panel_v2부터 시작하고 100종목은 데이터 품질 확보 후. PIT 상장·상폐, survivorship bias, 과거 universe membership 검증. 같은 날짜는 전 종목 동시 분할. 동일 시장 충격과 자산 간 상관 때문에 종목 수만큼 유효표본이 증가하지 않는다. 날짜별 전체 자산 block 공동 bootstrap, Samsung target/전체 패널/업종별 별도 보고.

상태: 실행 | 50종목(기본)과 20종목, 업종별은 `industry.csv`(현재 업종명 기준). 100종목과 종목 embedding은 후속


## §7.1

### STDF-SPEC-§7.1-01
> 기존 R0의 고정 beta 대신 session별 residual predictor coefficient를 작게 변화하도록 모델링. factor exposure $\beta$와 alpha prediction coefficient $\gamma$는 구별한다. 첫 실험은 R0와 동일 14피처 + label만 사용하고 factor/lag와 통합하기 전 standalone으로 비교.

상태: 실행 | stdf/models.py `drift`

### STDF-SPEC-§7.1-02
> $$
> e^s_{i,t+1}=y^s_{i,t+1}-m^s_{i,t}
> =\mathbf z_{i,t}^{s\top}\boldsymbol\theta^s_{i,t}+\varepsilon^s_{i,t+1},
> \quad \varepsilon^s_{i,t+1}\sim\mathcal N(0,R^s_{i,t}),
> $$

상태: 실행 | stdf/models.py `drift`

### STDF-SPEC-§7.1-03
> $$
> \boldsymbol\theta^s_{i,t}
> =\Phi_s\boldsymbol\theta^s_{i,t-1}+\mathbf u^s_{i,t},
> \quad \mathbf u^s_{i,t}\sim\mathcal N(0,Q_s).
> $$

상태: 실행 | stdf/models.py `drift`

### STDF-SPEC-§7.1-04
> 초기 state prior N(0,P0), P0 ridge prior와 일치시켜 과대 계수 방지. $\Phi=\phi I$ 초기; $\phi \in\{1,0.995\}$ 및 소수 Q/R 후보는 사전 고정 heuristic. Q diagonal/shared scalar, R는 train residual scale 또는 당시 이용 가능한 GARCH variance. 특정 feature별 독립 process variance 학습은 과적합 가능성이 커 초기 제외. Q=0, phi=1은 state transition이 없는 recursive linear comparator. 초기 P0와 R에 따라 ridge/recursive least squares와 연결된다. Random walk state와 mean reversion state는 별도 후보. Drift가 존재한다고 가정만 하지 말고 fixed, rolling, discounted RLS, DLM 동일 정보에서 검증.

상태: 실행 | 14개가 아니라 R0의 15개 입력(4-01 참조)


## §7.2

### STDF-SPEC-§7.2-01
> 시점 t에서 이전 posterior $(\hat\theta_{t-1},P_{t-1})$로부터 prior:

상태: 실행 | stdf/models.py `filter_block`, `kalman_step`

### STDF-SPEC-§7.2-02
> $$
> a_t=\Phi\hat\theta_{t-1},\quad
> P_t^-=\Phi P_{t-1}\Phi^\top+Q.
> $$

상태: 실행 | stdf/models.py `filter_block`, `kalman_step`

### STDF-SPEC-§7.2-03
> 당시 실제 maturity가 완료된 관측 e와 해당 origin의 feature z에 대해:

상태: 실행 | stdf/models.py `filter_block`, `kalman_step`

### STDF-SPEC-§7.2-04
> $$
> v=e-z^\top a_t,\quad S=z^\top P_t^-z+R,\quad
> K_t=P_t^-z/S,
> $$

상태: 실행 | stdf/models.py `filter_block`, `kalman_step`

### STDF-SPEC-§7.2-05
> $$
> \hat\theta_t=a_t+K_tv,\quad
> P_t=(I-K_tz^\top)P_t^-(I-K_tz^\top)^\top+K_t R K_t^\top.
> $$

상태: 실행 | stdf/models.py `filter_block`, `kalman_step`

### STDF-SPEC-§7.2-06
> 위 식은 한 관측의 state와 label이 적법하게 정합된 경우이다. 세션별 label maturity가 다르므로 label이 관측되기 전 posterior update 금지. 예를 들어 close t에서 N(t)과 D(t)는 이미 mature이지만 OO(t+1→t+2)는 아직 미성숙. 상태를 origin별로 indexing하는 경우 delayed/out-of-sequence measurement는 당시 state에 대한 업데이트 후 replay 또는 별도 fixed-lag filter가 필요하며, 늦게 도착한 label을 현재 state의 동시 관측으로 처리하지 않는다. 최초에는 N/D 1일, 시계열별 chronological event 순서로 구현. 정보가 없는 기간은 prediction step만 수행. 다중 horizon의 중첩·지연 측정 처리 전 naive Kalman update 금지. Filtering만 사용, RTS smoothing 및 미래 데이터 fitting은 테스트 경로에 금지.

상태: 실행 | OO는 2일 늦게 갱신한다. 5일 이상은 원문대로 filter를 쓰지 않는다


## §7.3

### STDF-SPEC-§7.3-01
> $$
> \hat y_{t+1|t}=m_t+z_t^\top a_{t|t^-},\quad
> V_{t+1|t}=z_t^\top P_{t|t^-}z_t+R_t.
> $$

상태: 실행 | stdf/report.py `distributions`

### STDF-SPEC-§7.3-02
> notation에서 prior/posterior의 실제 timestamp를 로그로 저장한다. R은 aleatoric component, P term은 state uncertainty. 이 분산을 미래 상태 변화, factor error 및 N-D covariance까지 반영한 전체 분산으로 착각하지 않는다. Student-t filter는 후속 robustness. Parameter uncertainty 및 regime drift 모니터링. Q가 크면 잡음 추적, 작으면 drift 적응이 느림. 목적은 MSE 개선이며 Kalman 모델의 Gaussian 가정은 실제 fat tail 금융수익률을 완전히 표현하지 못할 수 있다.

상태: 실행 | 상태값, 불확실성, 마지막으로 반영한 날짜는 `artifacts/coefficients.parquet`. Student-t filter는 후속


## §8.1

### STDF-SPEC-§8.1-01
> S0: R0 exact baseline. S1: session-specific R0. S2: fixed lag ridge. S3: standalone DLM. F0: factor + pooled/partial residual. F1: factor/lag/DLM 적합한 branch만 결합. Initial full model은 Transformer 없이 실행 가능. CHIN static pair는 직전 후보 대비 OOS 추가 성능 및 synthetic gate 통과 시 별도 correction.

상태: 실행 | CHIN pair는 T0가 없어 조건 미충족으로 보류

### STDF-SPEC-§8.1-02
> 최종 session mean:

상태: 실행 | stdf/models.py `finish`

### STDF-SPEC-§8.1-03
> $$
> \hat\mu^s_{i,t}
> =b^s_{i,t}+\lambda_s\left[
> \hat\beta_{i,t}^{s\top}\hat f^s_{t+1|t}
> +\hat a^s_{i,t+1|t}-b^s_{i,t}
> \right],\quad 0\le\lambda_s\le 1.
> $$

상태: 실행 | stdf/models.py `finish`

### STDF-SPEC-§8.1-04
> b는 동일 target의 historical mean 또는 검증된 R0(시계/세션별 사전 결정). 외부 teacher 없음. 모델 차이는 신규 branch의 OOF correction으로 calibration. 새 구조의 가치가 없으면 lambda=0으로 복귀. $\lambda^*=\operatorname{clip}_{[0,1]}\sum_i e_i d_i/(\sum_i d_i^2+\eta)$는 과거 독립 calibration에서 추정하며 e = actual y - base, d = candidate - base. 같은 data를 hyperparam 선택 및 calibration에 중복 활용하지 않는다. Session-sum과 직접 CC calibrator는 별도 후보로 평가하고 additive identity를 유지하는 설계를 명시한다.

상태: 실행 | 과거평균(기본)과 R0 두 기준선. SUM과 SUM-calibrated를 따로 보고


## §8.2

### STDF-SPEC-§8.2-01
> $$
> y^s_{i,t+1}\mid\mathcal F_t\sim t_{\nu_s}(\mu^s_{i,t},\sigma^s_{i,t}),\quad \nu_s>2.
> $$

상태: 실행 | stdf/report.py `distributions`, `session_sum`

### STDF-SPEC-§8.2-02
> GARCH-t를 standalone distribution benchmark/선택적 scale로 사용하거나 session별 실제 residual을 이용한 분포 head를 fit. GARCH 예측을 모사하는 teacher loss 금지. t-scale과 SD 관계 $\mathrm{SD}=\sigma\sqrt{\nu/(\nu-2)}$. 분산 평가 NLL, CRPS, PIT, coverage, interval width 및 VaR breach 별도. Reporting: 평균 R², 분포 score, 경제성 분리. Mean head가 약한데 NLL 개선으로 보완 주장 금지.

상태: 실행 | stdf/report.py `distributions`, `session_sum`

### STDF-SPEC-§8.2-03
> $$
> \mu^{CC}=\mu^N+\mu^D,\quad
> V^{CC}=V^N+V^D+2\,\mathrm{Cov}(y^N,y^D\mid\mathcal F_t^C).
> $$

상태: 실행 | stdf/report.py `distributions`, `session_sum`

### STDF-SPEC-§8.2-04
> 두 Student-t marginal의 합이 일반적으로 Student-t라고 가정하지 않는다. 같은 cutoff의 OOF N/D residual로 covariance 또는 joint residual distribution을 추정(표본 부족 시 shrink/PSD 보장)하거나 direct CC 분포와 비교. 결합 예측 샘플의 quantile 계산. Factor residual variance도 공통 factor와 idio covariance 및 exposure 불확실성 고려. 단순 독립 가정은 대조군. 로그수익률 중앙값에서 가격 중앙값을 변환할 수 있으나 mean log return의 exp가 mean price가 아니다. 특히 비절단 Student-t log return의 exp 기대값은 유한하지 않으므로 기대가격을 해당 분포의 moment로 제시하지 않는다.

상태: 실행 | stdf/report.py `distributions`, `session_sum`


## §9.1

### STDF-SPEC-§9.1-01
> 2007-10-05~2024-12-18: 기존 17 windows는 반복 실험에 사용된 개발 구간. Outer fit은 해당 cutoff에 모든 label maturity, inner preprocessor는 각 train fit. Inner selection/early stop → 별도 과거 OOF calibration → outer prediction. 2024-12-19 이후 잠금 테스트의 실제 데이터를 모델 선택·plot inspection·threshold 조정에 사용 금지. 실제 test는 release pipeline과 hyperparameter search rule을 frozen한 뒤 1회. 사전 정의 periodic/online filter update는 maturity 조건 하 허용, test 성적을 보며 설정 변경 금지.

상태: 실행 | 2024-12-19 이후는 읽는 즉시 잘라낸다. 잠금 시험은 하지 않았다

### STDF-SPEC-§9.1-02
> 최소 탐색 후보, 3개 이상 적법 과거 selection blocks(긴 horizon은 별도로 충분한 길이). 동일 dates/seed/trial budget. Model selection score:

상태: 실행 | 선택 구간 3개 이상, 60·120일은 500일 단위. 모든 모델이 같은 시드(0)를 쓴다

### STDF-SPEC-§9.1-03
> $$
> q_{k,s}=\frac{\mathrm{SSE}_{k,s}(\hat y)}{\mathrm{SSE}_{k,s}(m)},\qquad
> J_s=\bar q_s+\alpha\widehat{\mathrm{SE}}_{\rm block}(\bar q_s).
> $$

상태: 실행 | configs/stdf_net.yaml, hr/core.py

### STDF-SPEC-§9.1-04
> Heuristic alpha=0/1 비교, 동등 후보는 단순 모델. 17 folds/128 조합을 독립 검정으로 취급하지 않는다. 기존 HR-CHIN의 고정-config vs robust selection 및 leakage guards 재사용. Fixed config와 seed를 pre-register.

상태: 실행 | alpha 0, 1과 고정 설정 비교


## §9.2

### STDF-SPEC-§9.2-01
> 기존 real X의 correlation/availability를 유지한 상태에서 다음 DGP를 생성; label은 원자료와 별도 저장. Train-only standardize S, noise 독립/market common shock/fat tail 대조.

상태: 실행 | 꼬리가 두꺼운 잡음(t4)은 단일 종목 신호에, 공통 충격은 패널에 적용

### STDF-SPEC-§9.2-02
> $$
> Y=\sqrt\rho S(X)+\sqrt{1-\rho}\epsilon,\qquad \rho\in\{0,0.01,0.03,0.10\}.
> $$

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-03
> | DGP | 알려진 신호 | 검증 목적 |

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-04
> | Null | no signal, shared market shock optional | 허위 activation/selection |

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-05
> | Session | N의 US-lag signal과 D의 별도 신호 및 반대 sign | direct CC vs split, cutoff 검사 |

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-06
> | Lead-lag | known lag coefficient/basis, fixed delayed effect | exact Ridge vs basis |

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-07
> | Factor | common S + asset-specific residual, known loadings | factor/residual 분해 및 pooling |

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-08
> | Drift | piecewise/smooth coefficient drift | static/rolling/DLM |

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-09
> | Stationary | fixed coefficient | DLM이 불필요하게 잡음 추적하는지 |

상태: 실행 | stdf/synthetic.py

### STDF-SPEC-§9.2-10
> | Pair (optional) | known pair lag | CHIN 추가 전 회수 |

상태: 조건 미충족으로 보류 | 선택 항목. T0가 없어 CHIN을 붙이지 않는다

### STDF-SPEC-§9.2-11
> 각 DGP에서 oracle S는 평가용, 모델에 teacher로 제공하지 않는다. Direct known-feature Ridge는 actual synthetic label로 추정해 표현과 optimization 분리. R² recovery=100×R²_model/R²_oracle (동일 target·baseline·date, oracle R² 작거나 음수이면 비율 미보고). 3% 신호의 50% 회수율은 초기 heuristic, null에서는 false activation·MSE·bias·amplitude. 5개 window, 최소 4~8 seed를 사전 고정. Factor common shock 및 lag drift는 session-specific 동일 cutoff 조건. DLM은 stationary에서 과도한 손실 여부 필수. 실제 자료에서 예측력 존재를 의미하지 않음.

상태: 변경 | 시드 1개, 신호마다 잡음 한 벌(DEVIATIONS.md). 나머지는 실행했다. 세션 판정 기준은 합성 결과를 본 뒤, 실제 결과를 보기 전에 고쳤다(configs/stdf_net.yaml)


## §10

### STDF-SPEC-§10-01
> | ID | 모델 / 실험 | 독립 확인 대상 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-02
> | D0 | 데이터 수정 전후 R0, 동일 dates | 누수·정정 영향 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-03
> | D1 | 저장된 R0의 시간 정합 및 거래 interval 재평가 | forecast/execution mismatch |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-04
> | S0 | 기존 CC R0, historical mean, zero, GARCH-t | 기준선 |

상태: 실행 | GARCH-t는 평균이 과거평균과 같아 분포로 비교한다

### STDF-SPEC-§10-05
> | S1 | close-t N/D Ridge + 합성 CC | 세션 분해 자체 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-06
> | S2 | preopen D/OO 직접 Ridge | 신규 정보 가치 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-07
> | S3 | close-t OO 직접 Ridge | 타깃 정합 효과 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-08
> | L0 | fixed distributed lag Ridge | lead-lag 표현 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-09
> | L1 | low-rank/smooth lag extension | L0 추가 가치 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-10
> | K0 | fixed vs rolling Ridge/discounted RLS | drift 대응 최소 비용 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-11
> | K1 | DLM vs K0 (same labels) | 시간 가변 계수 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-12
> | F0 | direct pooled Ridge vs factor + pooled residual | 공통 요인 분리 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-13
> | F1 | factor + partial pool residual | 종목 편차 |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-14
> | T0 | 통과한 session/factor/lag/DLM 조합 | STDF-Net full |

상태: 조건 미충족으로 보류 | R0보다 낫다고 확인된 모듈이 2개 이상이어야 한다. `manifest.json`의 decision

### STDF-SPEC-§10-15
> | T1 | nonlinearity/CHIN/attention 선택 | T0 대비 추가 효과 |

상태: 조건 미충족으로 보류 | T0가 R0를 이긴 뒤에만 한다

### STDF-SPEC-§10-16
> | U0 | fixed equal combination (base, selected models) | forecast error correlation 및 variance |

상태: 실행 | stdf/evaluate.py

### STDF-SPEC-§10-17
> D0→S0/S1/S2/S3→L0/K0/K1/F0/F1을 따로 실행. T0를 한꺼번에 학습하지 않는다. S1이 CC 기준선에 비해 개선 없으면 session split은 진단 결과로만 유지. S2는 C1-D와 같은 날짜/타깃에서 비교; information set 차이라 구조 효과로 해석 금지. 1일 primary CC/OO는 각각 다른 estimand, primary 결정은 사전 지정. 제안 기본: CC는 기존 비교 primary, OO/D는 별도 execution-aligned research endpoint. 장기 horizon 및 다른 조합은 탐색. DLinear는 저비용 strong benchmark, PatchTST 또는 기타 attention은 자원·시간 남고 신규 데이터에서 근거 있을 때. LightGBM은 독립 baseline으로만 가능하며 교사로 사용하지 않음.

상태: 실행 | DLinear와 PatchTST는 사용자 지시로 보류. LightGBM은 기존 결과를 인용하고 교사로 쓰지 않는다


## §11.1

### STDF-SPEC-§11.1-01
> $$
> R^2_{\mathrm{OOS},s}=1-\frac{\sum_t (y^s_t-\hat y^s_t)^2}{\sum_t(y^s_t-m^s_t)^2}.
> $$

상태: 실행 | stdf/report.py `score`

### STDF-SPEC-§11.1-02
> 각 세션/target별 historical mean을 maturity 완료 자료로 구성; direct CC 비교는 동일 denominator. 기존 R0 대비 incremental R²:

상태: 실행 | stdf/report.py `score`

### STDF-SPEC-§11.1-03
> $$
> R^2_{\mathrm{inc},s}=1-\frac{\mathrm{SSE}_{s}(\mathrm{candidate})}{\mathrm{SSE}_{s}(\mathrm{R0})}.
> $$

상태: 실행 | stdf/report.py `score`

### STDF-SPEC-§11.1-04
> RMSE, MAE, directional precision/recall, calibration slope, factor/residual/total loss, panel date-average rank IC (relative return task인 경우), correlation/turnover/fallback 측정. Date paired loss differential로 HAC 또는 moving-block bootstrap, panel all-assets synchronized date block. 1일에도 autocorrelation 확인. block 길이 sensitivity, seed variance, 60/120일 검정력 명시. Nested regression의 Clark-West는 조건 충족 시 보조 지표. 다중 비교와 repeated dev를 고려해 exploratory/confirmatory 사전 구분. Early subperiod exclusion은 진단용, 전체 17 windows primary.

상태: 변경 | 시드 변동은 재지 않았다(DEVIATIONS.md). 나머지 지표는 실행


## §11.2

### STDF-SPEC-§11.2-01
> Stop/threshold 규칙을 보고서 결과에 맞춰 다시 선택하지 않는다. 실제 실행 interval의 simple total return $R^{exec}$로 시뮬레이션하고 포지션 q와 편도 cost c에 대한 근사:

상태: 실행 | stdf/report.py `money`

### STDF-SPEC-§11.2-02
> $$
> R^{net}_{t+1}=q_t R^{exec}_{t+1}-c_t|q_t-q_{t-1}|-\mathrm{slippage}_t.
> $$

상태: 실행 | stdf/report.py `money`

### STDF-SPEC-§11.2-03
> 실현 PnL은 multiplicative wealth 및 실제 체결/position exposure 시각으로 검증, 세금·배당·corporate action·cash interest 가정 명시. 15bp 편도면 가정상 왕복 30bp(슬리피지 별도); 포지션 유지/변경 횟수에 따라 실제 비용 다름. 단순 forecast threshold 30bp를 모든 상황의 비용 최적 임계값으로 해석하지 않는다. Optional optimizer 는 동일 신호로 no-trade band 또는 turnover penalty:

상태: 실행 | 세금과 배당은 넣지 않았다(사용자 지시). 현금 이자는 0

### STDF-SPEC-§11.2-04
> $$
> \max_{q\in[0,1]} q\hat\mu -\frac{\gamma}{2} q^2\hat V-c|q-q_{prev}|.
> $$

상태: 보류 | 선택 사항. 매매 규칙을 더 고르지 않는다

### STDF-SPEC-§11.2-05
> 여기서 목적은 연구용 정책 비교이며 실제 매매/최적 투자 규칙 권고 아님. 초기에는 parameter 고정 및 locked protocol. 신호 품질과 정책 효과를 분리하고 비용 전/후/미체결 sensitivity 및 buy-and-hold·cash 동일 dates benchmark. 128개 조합에 대해 더 많은 선택을 반복하지 않는다. 사용자 요청은 방법론 설계이며 실계좌 주문/투자 추천을 수행하지 않는다.

상태: 실행 | stdf/report.py `money`


## §11.3

### STDF-SPEC-§11.3-01
> - Corrected snapshot 및 exact cutoff/time target tests.

상태: 실행

### STDF-SPEC-§11.3-02
> - 동일 target/same forecast dates에서 R0 대비 incremental OOS loss 개선, seed/period sensitivity, 불확실성.

상태: 변경 | 시드 민감도 제외(DEVIATIONS.md). 기간 민감도와 불확실성은 보고

### STDF-SPEC-§11.3-03
> - synthetic stage에서 known signal 회수 및 null 안정을 검증. 비용 이득 없으면 복잡 구조 불채택.

상태: 실행

### STDF-SPEC-§11.3-04
> - Panel은 전체 평균과 삼성전자 target 성능이 모두 공개될 것. 삼성전자 성과 악화가 panel로 가려지지 않게.

상태: 실행

### STDF-SPEC-§11.3-05
> - 독립 잠금 테스트 이전 새 후보, weight, target 및 trade evaluation 규칙 freeze.

상태: 실행 | 규칙은 `configs/stdf_net.yaml`에 고정. 잠금 시험은 하지 않았다

### STDF-SPEC-§11.3-06
> - 의미 있는 개선이 없으면 R0 또는 historical mean 유지. 실제 자본 투입 및 수익 보장 없음.

상태: 실행 | 결과 문서의 결론

### STDF-SPEC-§11.3-07
> - 2024-12-19 이후 잠금 구간에 대해 장기 성숙 표본을 실제 확인하고, 유의성 근거 부족 시 추가 미래 표본 축적.

상태: 보류 | 잠금 구간은 보지 않는다


## §12.1

### STDF-SPEC-§12.1-01
> - data/pit_calendar, data/corrected_snapshot, data/universe, data/asof_store

상태: 실행 | data/calendar.py, stdf/snapshot.py, stdf/panel.py `load`. 별도 asof_store는 만들지 않고 기존 스냅샷을 쓴다

### STDF-SPEC-§12.1-02
> - targets/session_labels, targets/execution_intervals

상태: 실행 | stdf/data.py

### STDF-SPEC-§12.1-03
> - features/r0, features/session_lag, features/market_delta, features/distributed_lag

상태: 실행 | ra/shortcuts.py, stdf/data.py

### STDF-SPEC-§12.1-04
> - models/session_ridge, models/dynamic_factor, models/partial_pool, models/dlm, models/scale

상태: 실행 | stdf/models.py, stdf/panel.py

### STDF-SPEC-§12.1-05
> - training/purged_split, training/selection, training/rolling_exposure, calibration/oof

상태: 실행 | hr/core.py, stdf/panel.py `exposures`

### STDF-SPEC-§12.1-06
> - evaluation/forecast, evaluation/paired, evaluation/session_pnl

상태: 실행 | stdf/report.py

### STDF-SPEC-§12.1-07
> - serving/forecast_registry, serving/cutoff_guard, serving/shadow_log

상태: 조건 미충족으로 보류 | 채택한 모델이 없다. 같은 기능은 R0용으로 serving/registry.py, predict.py, store.py에 있다

### STDF-SPEC-§12.1-08
> 기존 artifact를 덮어쓰지 말고 stdf_net prefix. Model decision manifest에 target_id, cutoff policy, data version, calendar, train window, hyperparams, seed, label maturity rule, model/scaler/factor/exposure/calibration artifact hash, optional fallback.

상태: 실행 | experiments/stdf_net/manifest.json, choices.csv


## §12.2

### STDF-SPEC-§12.2-01
> 전제: 단일 instrument의 실제 거래일 grid가 완성되어 있고, 동일 가격 조정 체계의 O/C arrays. 누락 row를 삭제하지 않으며 NaN을 유지. Label array의 각 index는 close t origin. 본 예제는 label 계산 단위시험용이고 PIT data ingestion/label timestamp/maturity 검증은 별도 모듈에서 수행해야 한다.

상태: 실행 | stdf/data.py에 예제 그대로 사용

### STDF-SPEC-§12.2-02
> ~~~python
> from __future__ import annotations
> import numpy as np
> from numpy.typing import NDArray
>
> Float = NDArray[np.float64]
>
> def session_targets(open_: Float, close: Float) -> dict[str, Float]:
>     """O(n), close-t origin; missing/invalid prices remain NaN."""
>     if open_.ndim != 1 or close.shape != open_.shape:
>         raise ValueError("Expected matched 1D session arrays")
>     n = open_.size
>     o = np.full(n, np.nan)
>     c = np.full(n, np.nan)
>     np.log(open_, out=o, where=np.isfinite(open_) & (open_ > 0))
>     np.log(close, out=c, where=np.isfinite(close) & (close > 0))
>     nret, dret, cc, oo = (np.full(n, np.nan) for _ in range(4))
>     nret[:-1] = o[1:] - c[:-1]
>     dret[:-1] = c[1:] - o[1:]
>     cc[:-1] = c[1:] - c[:-1]
>     oo[:-2] = o[2:] - o[1:-1]
>     return {"N": nret, "D": dret, "CC": cc, "OO": oo}
> ~~~

상태: 실행 | stdf/data.py에 예제 그대로 사용


## §12.3

### STDF-SPEC-§12.3-01
> O(p²) when transition Phi=phi I, Q covariance matrix. 이 함수는 한 label이 해당 state 시점과 정합되었을 때만 호출. Delayed label dispatch/maturity/replay는 포함되지 않는다. P, Q는 symmetric PSD, R>0 전제; production에서는 input validation and square-root filter 또는 PSD stability check 권장.

상태: 실행 | stdf/models.py에 예제 그대로 사용. 여러 설정을 한 번에 푸는 `filter_block`이 예제와 같은 값인지 시험한다

### STDF-SPEC-§12.3-02
> ~~~python
> def kalman_step(
>     mean: Float, cov: Float, z: Float, actual_residual: float,
>     phi: float, process_cov: Float, observation_var: float,
> ) -> tuple[Float, Float]:
>     """One aligned scalar observation; no smoothing or future inputs."""
>     p = mean.size
>     if (mean.shape != (p,) or z.shape != (p,) or
>         cov.shape != (p, p) or process_cov.shape != (p, p) or
>         observation_var <= 0):
>         raise ValueError("Invalid state or observation shapes")
>     prior = phi * mean
>     p_prior = phi**2 * cov + process_cov
>     pz = p_prior @ z
>     innov_var = float(z @ pz + observation_var)
>     if not np.isfinite(innov_var) or innov_var <= 0:
>         raise ValueError("Invalid innovation variance")
>     gain = pz / innov_var
>     post = prior + gain * (actual_residual - z @ prior)
>     # Joseph form expanded for a scalar measurement: O(p^2).
>     post_cov = (p_prior - np.outer(gain, pz)
>                 - np.outer(pz, gain) + innov_var * np.outer(gain, gain))
>     return post, (post_cov + post_cov.T) / 2
> ~~~

상태: 실행 | stdf/models.py에 예제 그대로 사용. 여러 설정을 한 번에 푸는 `filter_block`이 예제와 같은 값인지 시험한다


## §12.4

### STDF-SPEC-§12.4-01
> RTX 4070 Ti 12GB 제한에서 첫 버전은 CPU Ridge/NumPy/SciPy/statsmodels 또는 arch 패키지 활용으로 충분할 가능성이 높으나 실측 필요. DLM scalar update O(p²)/state, explicit fixed lag O(BpK), shared factor K small. Panel date grouped parquet caching, common factor 계산 한 번, batch parallelization. GPU는 선택적 nonlinear/CHIN 이후만. Nested total runtime, peak CPU/GPU memory, inference p50/p95/p99, input availability miss rate, daily refit/online update latency, effective forecast coverage 기록.

상태: 실행 | GPU를 쓰지 않았다. `manifest.json`의 resources

### STDF-SPEC-§12.4-02
> 운영 shadow prediction은 실제 주문 없이 immutable log 저장. 기존 R0 serving의 KOSPI feed 지연 문제를 고려해 fallback mean, stale age cutoff, refuse-to-predict policy를 사전 정의. 모든 모델 동일 fallback scoring. 데이터 갱신 지연을 숨기거나 이미 종료된 거래에 과거 시각으로 예측을 삽입하지 않는다.

상태: 조건 미충족으로 보류 | 채택한 모델이 없어 매일 저장하지 않는다. R0의 저장 규칙은 그대로 유지한다


## §13

### STDF-SPEC-§13-01
> 1. 내부 연구 자료. 모델링 진행 보고서(S0, 2026-12-25), RA-TCHIN/HR-CHIN 개발 명세 및 실패 진단.

상태: 전제

### STDF-SPEC-§13-02
> 2. Lou, D., Polk, C., & Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. Journal of Financial Economics, 134(1), 192–213. https://doi.org/10.1016/j.jfineco.2019.03.011

상태: 전제

### STDF-SPEC-§13-03
> 3. Lo, A. W., & MacKinlay, A. C. (1990). When are contrarian profits due to stock market overreaction? Review of Financial Studies, 3(2), 175–205. https://www.nber.org/papers/w2977

상태: 전제

### STDF-SPEC-§13-04
> 4. Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. Review of Financial Studies. https://doi.org/10.1093/rfs/hhaa009

상태: 전제

### STDF-SPEC-§13-05
> 5. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering, 82(1), 35–45. (State-space filtering의 기본 방법)

상태: 전제

### STDF-SPEC-§13-06
> 6. Rapach, D. E., Strauss, J. K., & Zhou, G. (2010). Out-of-Sample Equity Premium Prediction: Combination Forecasts and Links to the Real Economy. Review of Financial Studies. https://doi.org/10.1093/rfs/hhp063

상태: 전제

### STDF-SPEC-§13-07
> 7. Cawley, G. C., & Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. JMLR, 11, 2079–2107. https://jmlr.csail.mit.edu/papers/v11/cawley10a.html

상태: 전제

### STDF-SPEC-§13-08
> 8. KRX Global. Trading hours / Off-hours Closing Price. https://global.krx.co.kr/contents/GLB/06/0602/0602010203/GLB0602010203T1.jsp (현행 안내; 역사적 제도 별도 확인 필요)

상태: 전제

### STDF-SPEC-§13-09
> 9. Campbell, J. Y., & Thompson, S. B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? RFS. https://doi.org/10.1093/rfs/hhm055

상태: 전제

### STDF-SPEC-§13-10
> STDF-Net의 구성요소 다수는 통계학 및 금융 선행연구에서 이미 알려져 있다. 새로운 연구 후보라는 의미는 사용자 프로젝트의 기존 CHIN 연구 계열과 문제 정의 및 핵심 구조가 다르다는 뜻이며, 학계에서 최초로 제안된 발명이라는 주장이 아니다. 연구 기여는 세션 정보집합에 맞춘 동일 target 비교, factor/lead-lag/DLM의 단계적 ablation, timing-aware 평가 및 약신호 검증을 통해 확인해야 한다. 성능 개선이 없으면 negative result를 그대로 보고한다.

상태: 전제


## 논문에만 있는 요구

### STDF-PAPER-§7.3-01
> 세션별 예측, 시장/업종 기여, 종목 고유 잔차, lag coefficient, dynamic coefficient 및 uncertainty trajectory, shrink 값과 fallback을 저장한다. 합산 검증, factor/lag coefficient의 안정성, perturbation sensitivity를 기록하되 인과효과로 해석하지 않는다.

상태: 실행 | stdf/explain.py, stdf/report.py `ledger`. `stability.csv`, `sensitivity.csv`, `artifacts/coefficients.parquet`, `artifacts/ledger.parquet`

### STDF-PAPER-§4-01
> direct known-feature Ridge, basis Ridge, 학습 projection을 순차 비교한다.

상태: 실행 | 합성시험의 `known`, `exact-lags`, `L0`, `L1-rank`

### STDF-PAPER-§7.1-01
> residual error correlation을 함께 평가한다.

상태: 실행 | `manifest.json`의 u0_error_correlation

### STDF-PAPER-§9.2-01
> Peak memory, 전체 nested fit 시간, p50/p95 latency, feed 지연 및 fallback coverage를 실측한다.

상태: 실행 | `manifest.json`의 resources, 결과표의 at_mean. 실제 매일 자료의 지연은 재지 않았다

### STDF-PAPER-§5-01
> 실현 factor 오라클을 사용한 total-return 성과는 보고하지 않는다.

상태: 실행 | 보고하지 않는다

### STDF-PAPER-§8.1-01
> 동일 dates, 5개 chronological window, 최소 4~8 seed를 사전 고정한다.

상태: 변경 | 시드 1개(DEVIATIONS.md)
