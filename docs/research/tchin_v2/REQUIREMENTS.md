# T-CHIN v2 요구사항 추적표 (REQUIREMENTS)

**원칙 (사용자 지시, 2026-12-19):** T-CHIN 논문·명세의 내용을 임의로 생략·단순화·변경하지 않는다. 이 표의 인용(`> ` 줄)은 원문 문장을 글자 그대로 옮긴 것이며 요약·의역은 금지다. 방법론을 다루는 모든 지침은 이 표의 ID와 원문 그대로의 인용으로만 쓴다. 원문과 다르게 구현해야 하면 `DEVIATIONS.md`에 기록하고 사용자 승인을 받는다.

**원문 파일:**
- 명세: `docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md`
- 논문: `docs/research/tchin_v2/T-CHIN_v2_논문초안.pdf` (수정 없는 텍스트 추출본: `docs/research/tchin_v2/T-CHIN_v2_논문초안.txt`)
- 논문 수식(이미지로 삽입되어 텍스트로 추출되지 않은 수식): `docs/research/tchin_v2/T-CHIN_v2_논문_수식.md`

**읽는 법:**
- ID `SPEC-§x.y-NN` = 명세 md의 절 x.y, `PAPER-§x.y-NN` = 논문의 절 x.y. `PAPER-§초록` = 1쪽 초록·설계의 핵심 상자, `PAPER-§재현성` = 10쪽 "연구 상태 및 재현성" 상자. 머리말(§0 앞)의 명세 상태 문장은 `SPEC-§0`에 둔다.
- 영역: `data`, `model`, `train`, `xai`, `eval`, `serving`, `trading`, `web`, `general`.
- `출처 차이:` 다른 문서(또는 같은 문서 안)의 대응 ID. 괄호 안 설명은 두 문서가 같은 주제를 다르게 다루는 차이이며, 둘 다 적용한다(합집합). 괄호 설명이 없으면 같은 취지의 대응 항목이다(세부 표현 차이는 각 인용 원문 참조). `—`는 대응 항목 없음.
- `수식:` 논문 쪽 항목 바로 뒤에 이미지 수식이 있으면 `T-CHIN_v2_논문_수식.md`의 해당 제목을 가리킨다. REQUIREMENTS의 수식 인용은 명세 md의 LaTeX 원문이다.
- `출처:` 줄의 ` — ` 뒤는 원문에서 그 문장이 속한 맥락이다: 표의 머리 행(원문 그대로), 목록·문단의 라벨(예: "수용 기준:" › "성능 우위:"), 상자·그림·캡션. 인용이 라벨 아래 항목에서 분리된 경우에도 라벨의 규범적 의미(예: 수용 기준)는 그대로 적용된다.
- 표 행은 원문의 표 행 그대로(명세는 markdown 행, 논문은 추출 텍스트 그대로) 인용한다.
- 논문 참고문헌 목록(10쪽)은 규범적 문장이 아니므로 항목으로 두지 않는다(원문은 추출본 PAGE 10 참조). 명세 §10의 문헌 목록은 `general` 항목으로 통째 인용한다.

---

### SPEC-§0-01
- 출처: 명세 §0 (머리말 상태 문장, §0 앞)
- 영역: general
- 출처 차이: —
> 작성일: 2026-12-18 | 상태: 연구·개발 제안 (신규 실증 미수행)

### SPEC-§0-02
- 출처: 명세 §0
- 영역: general, model
- 출처 차이: —
> T-CHIN을 CHIN v2의 명시적 비선형 상호작용 학습에서 출발해 CHIN v3.1-Lite의 예산 인식형 구조 탐색, CHIN-XAI의 내재적 설명을 결합한 금융 다중 시계 모델로 확장한다.

### SPEC-§0-03
- 출처: 명세 §0
- 영역: general, eval
- 출처 차이: PAPER-§초록-17 (논문은 "단순 기준 모형의 승리도 허용"을 함께 명시)
> 최우선 기준은 **독립적인 미래 기간에서의 예측 성능**이다.

### SPEC-§0-04
- 출처: 명세 §0
- 영역: general
- 출처 차이: —
> 계산 효율과 설명력을 위해 성능을 희생하는 것을 기본 전제로 하지 않는다.

### SPEC-§0-05
- 출처: 명세 §0 — 표 행, 표 머리 `| 우선순위 | 원칙 |`
- 영역: general, eval
- 출처 차이: —
> | 1 | 수익률 점·분포 예측의 out-of-sample 성능 |

### SPEC-§0-06
- 출처: 명세 §0 — 표 행, 표 머리 `| 우선순위 | 원칙 |`
- 영역: general, eval, data
- 출처 차이: —
> | 2 | 시장 국면 변화, 종목 간 일반화, 누수 방지 및 불확실성 검증 |

### SPEC-§0-07
- 출처: 명세 §0 — 표 행, 표 머리 `| 우선순위 | 원칙 |`
- 영역: general, xai
- 출처 차이: PAPER-§초록-18
> | 3 | 설명의 완전성뿐 아니라 상호작용 복원·안정성 |

### SPEC-§0-08
- 출처: 명세 §0 — 표 행, 표 머리 `| 우선순위 | 원칙 |`
- 영역: general, train, serving
- 출처 차이: PAPER-§초록-19
> | 4 | 훈련·탐색·재학습·추론·설명의 실제 비용 |

### SPEC-§0-09
- 출처: 명세 §0 — 표 아래 모델 경로 목록 항목
- 영역: model
- 출처 차이: —
> **T-CHIN Full/Pure**: 명시적 시차·변수 상호작용 모델. 신규 구조의 독립적 성능 확인.

### SPEC-§0-10
- 출처: 명세 §0 — 표 아래 모델 경로 목록 항목
- 영역: model, train
- 출처 차이: —
> **T-CHIN-Lite**: 고정 기저 캐싱·벡터화·다중 충실도 탐색 및 희소 후보. Full과 비열등성을 비교.

### SPEC-§0-11
- 출처: 명세 §0 — 표 아래 모델 경로 목록 항목
- 영역: xai
- 출처 차이: —
> **T-CHIN-XAI**: 선택적 설명 모듈. 예측모형의 변경 없이 항별 출력 및 민감도 제공.

### SPEC-§0-12
- 출처: 명세 §0 — 표 아래 모델 경로 목록 항목
- 영역: model, train
- 출처 차이: PAPER-§7.1-02
> **T-CHIN-Distilled / Hybrid**: 독립 모델보다 성능이 좋을 경우 채택할 수 있는 별도 연구 경로. Teacher-free는 필수 제약이 아니다.

### SPEC-§0-13
- 출처: 명세 §0
- 영역: general, xai
- 출처 차이: PAPER-§1.1-04, PAPER-§1.1-05, PAPER-§1.1-06 (논문 표 1은 E04a 혼합차분 상관 0.79/0.05를 추가로 수록)
> 기존 CHIN-XAI 초안에 보고된 CHIN v2 E02 합성 결과는 강신호 R²=0.5에서 혼합차분 상관 0.81, 약신호 R²=0.03에서는 0.05였다. 강신호/약신호 기울기 부호 정확도는 0.96/0.84였다.

### SPEC-§0-14
- 출처: 명세 §0
- 영역: general
- 출처 차이: PAPER-§1.1-07, PAPER-§재현성-04
> 이는 기존 야구 실험 결과이며 T-CHIN 실측이 아니다.

### SPEC-§0-15
- 출처: 명세 §0
- 영역: general, xai
- 출처 차이: PAPER-§1.1-08
> 예측 적합도와 설명 복원이 별개라는 점이 금융 약신호 연구의 출발점이다.

### SPEC-§1-01
- 출처: 명세 §1
- 영역: data, serving
- 출처 차이: —
> 예측 시점 τ는 예컨대 한국거래소 당일 장 마감 직후로 고정한다.

### SPEC-§1-02
- 출처: 명세 §1
- 영역: data, model
- 출처 차이: PAPER-§2.1-01
> 대상 자산 a(초기 삼성전자, 후속 다종목), 거래일 t, lookback L, 변수 그룹 수 p, forecast horizon h∈H={1,5,20,60,120}를 정의한다. 60·120거래일은 약 3·6개월의 근사다.

### SPEC-§1-03
- 출처: 명세 §1
- 영역: data, model
- 출처 차이: 논문 p.3 수식(`T-CHIN_v2_논문_수식.md` p.3 첫 항목)은 X를 성분 표기 없이 ℝ^{L×p}로만 쓰고 h∈𝓗를 덧붙인다
> \mathbf X_{a,t}=[x_{a,t-\ell,j}]_{\ell=0}^{L-1}{}_{j=1}^{p}\in\mathbb R^{L\times p},
> \qquad y_{a,t,h}=\log (P_{a,t+h}/P_{a,t}).

### SPEC-§1-04
- 출처: 명세 §1
- 영역: data
- 출처 차이: PAPER-§2.1-03
> 각 그룹에는 원시 지표, 파생변수·결측 마스크가 들어갈 수 있다. p는 설명상 그룹 수이며 구현의 실제 feature 수 d와 구분한다.

### SPEC-§1-05
- 출처: 명세 §1
- 영역: data
- 출처 차이: PAPER-§2.1-04, PAPER-§2.1-05
> 조정가격 기준 수익률과 실제 명목 종가는 기업행동(배당·분할 등)이 있을 때 다르므로 가격 정의를 문서화하고, 원화 명목 종가를 원하면 기업행동 및 당시 알려진 조정 정보를 명시적으로 처리한다.

### SPEC-§1-06
- 출처: 명세 §1
- 영역: data, serving, web
- 출처 차이: PAPER-§4.3-01
> 로그수익률 예측의 가격 복원은 동일한 가격 정의에서만 유효하다.

### SPEC-§1.1-01
- 출처: 명세 §1.1 — 표 행, 표 머리 `| 그룹 | 입력 및 변환 | 주의 |`
- 영역: data
- 출처 차이: PAPER-§2.1-08 (논문 "자체/동종" 그룹은 대상·동종 종목을 합쳐 삼성전자, 하이닉스, NVDA, AMD, TSMC를 나열)
> | 대상 종목 | 삼성전자 OHLCV, 일별 로그수익률, 거래량 변화, 실현변동성, 수급 | 장 마감 시 실제 이용 가능 여부 확인 |

### SPEC-§1.1-02
- 출처: 명세 §1.1 — 표 행, 표 머리 `| 그룹 | 입력 및 변환 | 주의 |`
- 영역: data
- 출처 차이: PAPER-§2.1-08 (명세는 Micron, ASML 등을 추가, 논문은 거래소별 시각·휴장을 주의점으로 명시)
> | 동종 종목 | SK하이닉스, NVDA, TSMC, AMD, Micron, ASML 등 | 미국 전 거래 세션·휴일을 명시 |

### SPEC-§1.1-03
- 출처: 명세 §1.1 — 표 행, 표 머리 `| 그룹 | 입력 및 변환 | 주의 |`
- 영역: data
- 출처 차이: PAPER-§2.1-09 (논문은 ETF와 시장을 한 그룹으로 묶음)
> | 산업 ETF | SOXX, SMH, SOXL | SOXL은 일일 레버리지 상품이므로 장기 가격 수준의 해석 제한 |

### SPEC-§1.1-04
- 출처: 명세 §1.1 — 표 행, 표 머리 `| 그룹 | 입력 및 변환 | 주의 |`
- 영역: data
- 출처 차이: PAPER-§2.1-09 (명세는 KOSDAQ 추가)
> | 시장 | KOSPI, KOSDAQ, SPY, QQQ | 공통 요인과 시장 초과수익률 비교 |

### SPEC-§1.1-05
- 출처: 명세 §1.1 — 표 행, 표 머리 `| 그룹 | 입력 및 변환 | 주의 |`
- 영역: data
- 출처 차이: PAPER-§2.1-10 (명세는 VKOSPI, 2·10년 금리 및 스프레드를 추가, 논문은 "금리차"와 수준·차분·revision을 명시)
> | 거시 | USD/KRW, DXY, VIX, VKOSPI, Fear & Greed, 2·10년 금리 및 스프레드 | 시각/공표 지연·데이터 vintage |

### SPEC-§1.1-06
- 출처: 명세 §1.1 — 표 행, 표 머리 `| 그룹 | 입력 및 변환 | 주의 |`
- 영역: data
- 출처 차이: PAPER-§2.1-11 (명세는 Brent 추가)
> | 원자재 | WTI, Brent, 금, 구리 | 선물 롤·거래 시각·음수 가격 사례 주의 |

### SPEC-§1.1-07
- 출처: 명세 §1.1 — 표 행, 표 머리 `| 그룹 | 입력 및 변환 | 주의 |`
- 영역: data
- 출처 차이: PAPER-§2.1-11 (논문은 원자재와 산업을 한 그룹으로 묶음, 명세는 PER/PBR, EPS 전망, 수출, 데이터 라이선스를 추가)
> | 펀더멘털/산업 | 실적, PER/PBR, EPS 전망, DRAM/NAND 가격, 수출 | 공시일·revision·데이터 라이선스 확인 |

### SPEC-§1.1-08
- 출처: 명세 §1.1
- 영역: data
- 출처 차이: —
> 변환은 원시 가격을 맹목적으로 모두 로그변환하지 않는다.

### SPEC-§1.1-09
- 출처: 명세 §1.1
- 영역: data
- 출처 차이: —
> 금리는 bp 변화, 위험지수는 수준 및 변화, 가격은 양수 조건에서 로그수익률, 펀더멘털은 당시 알려진 스냅샷을 사용한다.

### SPEC-§1.1-10
- 출처: 명세 §1.1
- 영역: data
- 출처 차이: —
> 원시 값, 파생변수, 계산 창, 시각, 출처, 결측 규칙을 feature manifest로 관리한다.

### SPEC-§1.2-01
- 출처: 명세 §1.2 — §1.2 목록 첫째 항목
- 영역: data
- 출처 차이: PAPER-§2.2-03
> 각 관측치에 event_time, available_at, source_id, vintage, asset, value를 보관.

### SPEC-§1.2-02
- 출처: 명세 §1.2 — §1.2 목록 첫째 항목
- 영역: data
- 출처 차이: PAPER-§2.2-02
> 예측 cutoff τ 이하에서만 as-of join.

### SPEC-§1.2-03
- 출처: 명세 §1.2 — §1.2 목록 둘째 항목
- 영역: data
- 출처 차이: PAPER-§2.2-01
> 한국과 미국의 날짜를 그대로 조인하지 않는다. 동일 날짜 미국 장 마감 정보는 한국 장 마감 시점에 미래일 수 있다.

### SPEC-§1.2-04
- 출처: 명세 §1.2 — §1.2 목록 셋째 항목
- 영역: data
- 출처 차이: PAPER-§2.2-03 (논문은 결측 mask, stale age를 함께 저장)
> 휴장/발표 간격은 최신 관측값과 age/mask를 사용하되, 반복된 값의 수익률을 실제 0수익률로 오인하지 않는다.

### SPEC-§1.2-05
- 출처: 명세 §1.2 — §1.2 목록 셋째 항목
- 영역: data
- 출처 차이: —
> 무제한 forward-fill 및 미래 방향 보간 금지.

### SPEC-§1.2-06
- 출처: 명세 §1.2 — §1.2 목록 넷째 항목
- 영역: data, train
- 출처 차이: PAPER-§2.2-04 (명세는 시장 상태 인코더를 추가로 명시)
> 학습 fold로만 스케일러·winsorization 기준·기저 중심화·시장 상태 인코더·참조분포를 적합. 테스트 수정 금지.

### SPEC-§1.2-07
- 출처: 명세 §1.2 — §1.2 목록 다섯째 항목
- 영역: data
- 출처 차이: PAPER-§2.2-05 (논문은 발표값 수정의 누수 점검을 추가로 명시)
> 유니버스는 가능한 point-in-time 구성(상장폐지 포함), 종목 코드 변경·기업행동·생존자 편향 점검.

### SPEC-§1.2-08
- 출처: 명세 §1.2 — §1.2 목록 여섯째 항목
- 영역: data, train
- 출처 차이: PAPER-§7.2-03
> 예측 대상과 관측 거래일을 명시해 horizon별 label_start/end 및 유효 마스크를 생성. 120일 미성숙 레이블은 미관측으로 처리.

### SPEC-§1.2-09
- 출처: 명세 §1.2 — §1.2 목록 일곱째 항목
- 영역: data
- 출처 차이: PAPER-§2.2-06 (논문은 이용 권한을 명시)
> 실제 공개 데이터의 커버리지, 비용, 라이선스 및 장기 vintage 확보 가능성은 착수 시 검증. 모든 변수의 15년 데이터가 확보된다고 가정하지 않는다.

### SPEC-§2-01
- 출처: 명세 §2
- 영역: model, train, xai
- 출처 차이: PAPER-§3-01 (논문 그림 1과 같은 구조, 명세는 Student-t 주변 예측분포와 temporal racing을 도식에 명시)
> flowchart TD
>     A["X: B × L × d / mask · age"] --> B["고정 값 기저 캐시 + 변수별 다중 시차 기저/TCN"]
>     B --> C["변수별 경로 중심화 / 저랭크 투영"]
>     C --> D["주효과 + 2차 시차 상호작용 + 선택적 고차 atom"]
>     A --> E["과거 기반 시장 국면 인코더 / 마스킹"]
>     E --> F["Signed lag-mixture gate"]
>     F --> D
>     D --> G["공유 + horizon별 partial pooling"]
>     G --> M["Location μ"]
>     G --> S["Log-scale s"]
>     M --> T["Student-t 주변 예측분포"]
>     S --> T
>     T --> X["T-LFC · T-LIC · T-CFS · 선택적 T-CSI"]
>     T -. 학습 전용 OOF 의사잔차 .-> R["희소 후보 탐색 / temporal racing"]
>     R -. 확인된 후보만 .-> D

### SPEC-§2.1-01
- 출처: 명세 §2.1
- 영역: model
- 출처 차이: PAPER-§3.1-01
> 각 변수 j의 전체 과거 이력을 W_j로 취급한다. 중심화된 값 기저 b̃_{jb}와 시차 기저 ψ_a(ℓ)를 사용한다.

### SPEC-§2.1-02
- 출처: 명세 §2.1
- 영역: model
- 출처 차이: 논문 p.4 수식(z, u)과 동일
> z_{t,j,a,b}=\sum_{\ell=0}^{L-1}\psi_a(\ell)\widetilde b_{jb}(x_{t-\ell,j}),\quad
> u_{t,j,r}=\sum_{a,b}W_{j,r,a,b}z_{t,j,a,b}.

### SPEC-§2.1-03
- 출처: 명세 §2.1
- 영역: model
- 출처 차이: —
> 기저: B-spline/hinge(값), lag B-spline/고정 다중 스케일(시차).

### SPEC-§2.1-04
- 출처: 명세 §2.1
- 영역: model, train
- 출처 차이: PAPER-§3.1-02
> 학습 fold의 전체 경로 분포 Q_j에 대해 필요시 u를 추가 중심화한다.

### SPEC-§2.1-05
- 출처: 명세 §2.1
- 영역: model
- 출처 차이: PAPER-§3.1-03, PAPER-§3.1-04
> 변수별 TCN 또는 patch encoder는 표현력 비교군이며, 다른 변수의 입력을 인코더에서 혼합하지 않아 변수 그룹 정체성을 보존한다.

### SPEC-§2.1-06
- 출처: 명세 §2.1
- 영역: model, xai
- 출처 차이: PAPER-§3.1-03, PAPER-§6.2-04
> 비선형 TCN은 lag-basis의 정확한 시차별 항 분해를 보장하지 않으므로 시간별 설명은 CFS/CSI 등으로 전환한다.

### SPEC-§2.1-07
- 출처: 명세 §2.1
- 영역: model, train
- 출처 차이: —
> 다중 스케일은 1~5, 5~20, 20~120일을 초기 범위로 두되 최적 범위는 개발 창에서 선택.

### SPEC-§2.1-08
- 출처: 명세 §2.1
- 영역: model, train
- 출처 차이: PAPER-§8.2-01 (같은 값, 논문은 초기 20~40 그룹, batch 32~128 경량 후보부터 RTX 4070 Ti 12GB에서 프로파일링을 함께 명시)
> L=60/120/250, lag basis q=4/8/16, R=4/8/16을 초기 탐색값으로 사용.

### SPEC-§2.2-01
- 출처: 명세 §2.2
- 영역: model
- 출처 차이: 논문 p.4 수식은 2차·3차 항을 I^{(2)}, I^{(3)} 첨자 없이 I_{jk,h,t}, I_{jkl,h,t}로 표기
> I^{(2)}_{jk,h,t}=\sum_{r=1}^{R}\alpha_{jk,h,r}u_{t,j,r}u_{t,k,r},\quad
> I^{(3)}_{jkl,h,t}=\sum_{r=1}^{R}\alpha_{jkl,h,r}u_{t,j,r}u_{t,k,r}u_{t,l,r}.

### SPEC-§2.2-02
- 출처: 명세 §2.2
- 영역: model
- 출처 차이: PAPER-§3.2-01
> 시차별 고밀도 커널 A(ℓ,m)를 직접 저장하지 않고 투영 기저의 곱으로 근사한다.

### SPEC-§2.2-03
- 출처: 명세 §2.2
- 영역: model, train
- 출처 차이: PAPER-§3.2-02, PAPER-§3.2-03
> 고차 항은 2차 이후에 희소 탐색으로 추가한다.

### SPEC-§2.2-04
- 출처: 명세 §2.2
- 영역: model, eval
- 출처 차이: PAPER-§3.2-04
> Full은 더 높은 rank 또는 더 많은 후보를 허용하여 축소 편향을 검증한다.

### SPEC-§2.2-05
- 출처: 명세 §2.2
- 영역: model, general
- 출처 차이: —
> 원시 입력의 고차 비선형 관계를 명시적으로 학습하는 것이 목적이며 독립형 인코더만으로 모든 미래 변수의 구조적 인과관계를 식별할 수는 없다.

### SPEC-§2.3-01
- 출처: 명세 §2.3
- 영역: model
- 출처 차이: 논문 p.4 수식은 α^{(0)} 대신 α^{0}로 표기, 그 외 동일
> I_{jk,h,t}=\sum_r \left[\alpha^{(0)}_{jk,h,r}+\sum_m\gamma_{jk,h,r,m}\widetilde g_m(c_t^{-jk})\right]u_{t,j,r}u_{t,k,r}.

### SPEC-§2.3-02
- 출처: 명세 §2.3
- 영역: model
- 출처 차이: PAPER-§3.3-02 (명세는 fold별 참조 기준 중심화와 2M 등 범위 제약을 추가로 명시)
> g는 tanh로 bounded, fold별 참조를 기준으로 중심화. 필요시 2M 등 별도의 범위 제약을 둔다.

### SPEC-§2.3-03
- 출처: 명세 §2.3
- 영역: model, data
- 출처 차이: PAPER-§3.3-01
> c_t^{-jk}는 j,k와 그 파생변수 경로를 제외하고 cutoff 이전 정보만 인코딩한다.

### SPEC-§2.3-04
- 출처: 명세 §2.3
- 영역: model, xai
- 출처 차이: PAPER-§3.3-03, PAPER-§3.3-04
> 서로 다른 lag projection r의 혼합계수가 시장 국면에 따라 변하면 유효 lag shape도 변화한다. 단일 스칼라 gate만 곱하면 시차 커널의 크기/부호만 달라질 수 있으므로 구분한다.

### SPEC-§2.3-05
- 출처: 명세 §2.3
- 영역: model, xai
- 출처 차이: PAPER-§3.3-05
> 기본 상호작용과 context correction을 별도 ledger로 기록한다.

### SPEC-§2.3-06
- 출처: 명세 §2.3
- 영역: model, xai
- 출처 차이: —
> context가 여러 변수를 포함하면 이를 순수 2차 효과라고 부르지 않고 명시적 맥락 블록 또는 실제 포함 변수 집합으로 표시한다.

### SPEC-§2.3-07
- 출처: 명세 §2.3
- 영역: xai
- 출처 차이: PAPER-§6.1-01, PAPER-§6.1-02, PAPER-§6.1-03
> Q=⊗_j Q_j는 경로 단위 독립 참조로 시간 내 의존성은 보존하지만 변수 간 실제 상관은 제거한다. Q 아래에서의 정제와 관측 결합분포의 직교성·인과성은 다르다.

### SPEC-§2.3-08
- 출처: 명세 §2.3
- 영역: xai
- 출처 차이: PAPER-§6.1-04
> 게이트가 복합 집합에 의존하면 해당 집합에 맞춰 정제하거나 별도 context ledger를 유지한다.

### SPEC-§3.1-01
- 출처: 명세 §3.1
- 영역: model
- 출처 차이: 논문 p.5 수식(η)은 S∈𝒮 대신 Σ_S, G_{d,h}(X) 대신 G_{d,h}, (X_S) 인자 없이 표기
> 각 distribution parameter d∈{μ,s}와 horizon h에 대해
> $$
> \eta_{d,h}(X)=b_{d,h}+\sum_{S\in\mathcal S}\left(\overline F_{d,S}(X_S)+\Delta F_{d,S,h}(X_S)\right)+G_{d,h}(X),

### SPEC-§3.1-02
- 출처: 명세 §3.1
- 영역: model, train
- 출처 차이: 논문 p.5 수식(β, Ω_H)은 분포 파라미터 첨자 d 없이 β_{S,h}=β̄_S+δ_{S,h}, Ω_H=Σ_{S,h}‖δ_{S,h}‖²/(2τ_S²)로 표기
> \beta_{d,S,h}=\overline\beta_{d,S}+\delta_{d,S,h},\quad
> \Omega_H=\sum_{d,S,h}\|\delta_{d,S,h}\|_2^2/(2\tau_{d,S}^2).

### SPEC-§3.1-03
- 출처: 명세 §3.1
- 영역: model, train
- 출처 차이: PAPER-§4.1-02, PAPER-§4.1-03
> 공유와 horizon-specific 계수를 구분. Gaussian prior의 MAP 해석 가능.

### SPEC-§3.1-04
- 출처: 명세 §3.1
- 영역: model, eval
- 출처 차이: PAPER-§4.1-01
> 완전 공유, 완전 독립, partial pooling의 matched 대조군.

### SPEC-§3.1-05
- 출처: 명세 §3.1
- 영역: model, eval
- 출처 차이: —
> 목적별 공유/독립 기저 역시 검증한다.

### SPEC-§3.1-06
- 출처: 명세 §3.1
- 영역: model, train
- 출처 차이: —
> 모든 horizon의 대규모 신경망을 별도 학습하는 것이 기본은 아니다.

### SPEC-§3.2-01
- 출처: 명세 §3.2
- 영역: model
- 출처 차이: 논문 p.5 수식은 Y_{t,h}, μ_{t,h}, σ_{t,h}(자산 첨자 a 없음)로 표기하고 Var(Y|𝓕_t)=σ_h²ν_h/(ν_h−2)를 추가
- 수식: `T-CHIN_v2_논문_수식.md` — p.5 — Student-t 분포 수식 / p.5 — ν_h, Var 수식
> Y_{a,t,h}|\mathcal F_t\sim t_{\nu_h}(\mu_{a,t,h},\sigma_{a,t,h}),\quad
> \mu=\eta_{\mu,h},\quad \sigma=\exp(\eta_{s,h}),\quad \nu_h=2+\operatorname{softplus}(d_h).

### SPEC-§3.2-02
- 출처: 명세 §3.2
- 영역: model, xai
- 출처 차이: PAPER-§4.2-03
> 수치적으로 log-scale 제한 혹은 softplus+epsilon을 별도 대조군으로 둔다(제한/비선형 링크의 XAI를 분리).

### SPEC-§3.2-03
- 출처: 명세 §3.2
- 영역: model, serving
- 출처 차이: PAPER-§4.2-02
> ν>2는 수익률의 유한 분산 보장; σ는 scale이며 표준편차는 σ√(ν/(ν−2)).

### SPEC-§3.2-04
- 출처: 명세 §3.2
- 영역: model, serving, web
- 출처 차이: PAPER-§4.3-01 (논문 p.5 수식: P̂^{(0.5)}_{t+h}=P_t exp(μ_h), Pr(Y_{t,h}>0)=1−F_{ν_h}(−μ_h/σ_h), Q_{Y_h}(q)=μ_h+σ_hF^{-1}_{ν_h}(q))
> 이 모델에서 μ는 로그수익률 평균·중앙값이다. 가격 중앙값 P_t exp(μ), 상승확률 1−F_ν(−μ/σ), 수익률 분위수 μ+σF_ν^{-1}(q).

### SPEC-§3.2-05
- 출처: 명세 §3.2
- 영역: serving, web
- 출처 차이: PAPER-§4.3-02
> Student-t 로그수익률을 지수화한 가격 기댓값은 일반적으로 무한하므로 기대 종가로 표시하지 않는다.

### SPEC-§3.2-06
- 출처: 명세 §3.2
- 영역: serving, web
- 출처 차이: PAPER-§4.3-03, PAPER-§4.3-04 (논문은 결합 경로가 필요하면 별도 누적 증분 분포를 연구한다고 추가)
> 각 시계의 주변 예측구간은 결합 경로분포가 아니다.

### SPEC-§3.2-07
- 출처: 명세 §3.2
- 영역: model, train
- 출처 차이: 논문 p.5 수식은 상수항을 C(ν_h)로 묶고 C(ν)=½log(νπ)+logΓ(ν/2)−logΓ((ν+1)/2)로 별도 정의
> \ell_h=\log\sigma_h+\frac{\nu_h+1}{2}\log\left(1+\frac{(y_h-\mu_h)^2}{\nu_h\sigma_h^2}\right)
> +\frac12\log(\nu_h\pi)+\log\Gamma(\nu_h/2)-\log\Gamma((\nu_h+1)/2).

### SPEC-§3.2-08
- 출처: 명세 §3.2
- 영역: train
- 출처 차이: 논문 p.5 수식(𝓛)은 min_θ 없이 쓰고 정칙화 항 순서가 λ_HΩ_H+λ_2Ω_2+λ_3Ω_3+λ_LΩ_L+λ_GΩ_G
> \min_\theta \mathcal L=\sum_h w_h\frac{\sum_{a,t}m_{a,t,h}\ell_h}{\sum_{a,t}m_{a,t,h}}+
> \lambda_H\Omega_H+\lambda_G\Omega_G+\lambda_2\Omega_2+\lambda_3\Omega_3+\lambda_L\Omega_L.

### SPEC-§3.2-09
- 출처: 명세 §3.2
- 영역: train
- 출처 차이: PAPER-§4.2-04 (명세는 w_h가 사전 설정한 task 가중치이고 Ω_L 예로 2차 차분을 명시)
> m=유효 레이블 마스크, w_h 사전 설정한 task 가중치. Ω₂,Ω₃는 group shrinkage/계수 norm, Ω_L은 lag smoothness(예: 2차 차분), Ω_G는 gate 크기 제한.

### SPEC-§3.2-10
- 출처: 명세 §3.2
- 영역: train
- 출처 차이: PAPER-§4.2-01
> 목적별 return/risk 헤드의 NLL 공동 최적화는 mean과 scale의 상호 의존성을 고려한다.

### SPEC-§3.2-11
- 출처: 명세 §3.2
- 영역: train, eval
- 출처 차이: PAPER-§4.2-06
> 점 예측 최우선일 때 MSE/Huber 추가 대조군(고정된 목적과 가중치) 및 독립 location 모델을 비교한다.

### SPEC-§3.2-12
- 출처: 명세 §3.2
- 영역: train
- 출처 차이: PAPER-§4.2-05
> 다중 horizon 타깃은 미래 수익률 구간을 공유하므로 NLL 가중합은 marginal/composite objective이며 독립 결합 likelihood가 아니다.

### SPEC-§3.2-13
- 출처: 명세 §3.2
- 영역: model, serving
- 출처 차이: —
> 상승 확률은 우선 분포에서 직접 산출하고 별도 분류 헤드는 개선이 확인될 때만.

### SPEC-§3.2-14
- 출처: 명세 §3.2
- 영역: train
- 출처 차이: PAPER-§4.2-07 (명세는 CAGrad를 추가로 명시, 논문은 "PCGrad 등")
> 공유 파라미터 gradient cosine/norm, head별 성능 저하 동시 관측 시 PCGrad/CAGrad 후보만 실행. 가중합/독립 헤드로 충분하면 생략.

### SPEC-§4-01
- 출처: 명세 §4
- 영역: train
- 출처 차이: PAPER-§5.1-02 (논문 p.6 수식은 y_h, μ_h, σ_h로 첨자 t를 생략해 표기)
> Student-t location의 의사잔차:
> $$
> r_{t,h}=-\partial_{\mu}\ell_{t,h}=\frac{(\nu_h+1)(y_{t,h}-\mu_{t,h})}{\nu_h\sigma_{t,h}^2+(y_{t,h}-\mu_{t,h})^2}.

### SPEC-§4-02
- 출처: 명세 §4
- 영역: train
- 출처 차이: 논문 p.6 수식(φ_m, A_{m,h})과 같은 식, 논문은 "(또는 지역 window)"와 fold 내부 가중치 설명 없이 수식만 제시
> 각 후보 atom φ_m = ∏_{j∈S_m}ũ_{t,j,r_j} (또는 지역 window)와 fold 내부 가중치 ω_t에 대해
> $$
> A_{m,h}=\frac{|\sum_t\omega_t r_{t,h}\phi_m(X_t)|}{\sqrt{\sum_t\omega_t\phi_m(X_t)^2+\epsilon}}.

### SPEC-§4-03
- 출처: 명세 §4 — A_{m,h} 식 바로 다음 문단("이는" = 후보 점수 A_{m,h})
- 영역: train
- 출처 차이: PAPER-§5.1-03
> 이는 근사적인 loss 개선 방향 선별 점수이지 유의성 검정이 아니다.

### SPEC-§4-04
- 출처: 명세 §4 — A_{m,h} 식 바로 다음 문단
- 영역: train
- 출처 차이: PAPER-§5.1-04, PAPER-§5.1-05 (명세는 damped surrogate를 추가로 명시)
> Student-t의 관측 location Hessian은 큰 잔차에서 음수가 될 수 있으므로 Newton gain에 그대로 사용하지 않는다. 양의 Fisher curvature, damped surrogate 또는 실제 validation gain을 사용한다.

### SPEC-§4-05
- 출처: 명세 §4 — A_{m,h} 식 바로 다음 문단
- 영역: train
- 출처 차이: —
> Risk head는 log-scale gradient를 별도로 사용할 수 있으며 location residual과 혼동하지 않는다.

### SPEC-§4.1-01
- 출처: 명세 §4.1 — 탐색 절차 1단계
- 영역: train
- 출처 차이: —
> P1/P2로 주효과 및 2차 기준 모델을 구축. 시간 순서 OOF 예측과 레이블 만료 시점 확인.

### SPEC-§4.1-02
- 출처: 명세 §4.1 — 탐색 절차 2단계
- 영역: train
- 출처 차이: PAPER-§5.1-06
> 탐색 구간의 사전 관측 OOF 의사잔차에서 후보 atom을 chunk 단위 생성 및 점수화. 훈련 데이터의 in-sample 잔차 방식도 대조군.

### SPEC-§4.1-03
- 출처: 명세 §4.1 — 탐색 절차 3단계
- 영역: train
- 출처 차이: PAPER-§5.1-07
> 2차 top 후보를 확장하는 beam 탐색과 독립 3·4차 검색(초기 탐색 예산의 20% 예시)을 병행: 순수 XOR/국소 고차 누락 완화, 보장 아님.

### SPEC-§4.1-04
- 출처: 명세 §4.1 — 탐색 절차 4단계
- 영역: train, eval
- 출처 차이: PAPER-§5.1-08, PAPER-§5.1-09
> 별도 시간 블록에서 예측 개선과 활성 표본 수·유효 날짜 수·시장 국면 반복성 확인. 모두 탈락해도 허용.

### SPEC-§4.1-05
- 출처: 명세 §4.1 — 탐색 절차 5단계
- 영역: train
- 출처 차이: PAPER-§5.1-10 (명세는 복원/선택 변동 측정을 추가로 명시)
> 선택된 후보와 기본 모델을 전체 admissible training fold로 재적합하고 복원/선택 변동을 측정.

### SPEC-§4.1-06
- 출처: 명세 §4.1 — 탐색 절차 5단계 (5단계 둘째 문장)
- 영역: train, eval
- 출처 차이: PAPER-§5.1-06
> 미래 확증 구간으로 후보 선택 금지.

### SPEC-§4.2-01
- 출처: 명세 §4.2
- 영역: train
- 출처 차이: —
> from __future__ import annotations
>
> import torch
> from torch import Tensor
>
> @torch.no_grad()
> def interaction_scores(
>     atoms: Tensor, target: Tensor, location: Tensor,
>     scale: Tensor, df: Tensor, valid: Tensor,
>     weight: Tensor | None = None, eps: float = 1e-8,
> ) -> Tensor:
>     """Return [M,H] Student-t residual screening scores.
>
>     atoms [N,M], target/location/scale/valid [N,H], df [H].
>     weight [N,H]; nonnegative, fixed within a discovery fold.
>     Call on candidate chunks. Assumes finite atoms and valid predictions.
>     """
>     valid = valid.bool() & torch.isfinite(target)
>     y = torch.where(valid, target, location)
>     error = y - location
>     residual = (df + 1) * error / (
>         df * scale.square() + error.square() + eps
>     )
>     w = valid.to(atoms.dtype)
>     if weight is not None:
>         w = w * weight.to(atoms.dtype)
>     numerator = (atoms.T @ (w * residual)).abs()
>     denominator = (atoms.square().T @ w).add(eps).sqrt()
>     return numerator / denominator

### SPEC-§4.2-02
- 출처: 명세 §4.2 — 위 점수 연산 코드에 대한 문단
- 영역: train
- 출처 차이: —
> O(NMH) 연산(일반 dense matmul 기준), 후보 C개 chunk 메모리 O(NC+NH+CH).

### SPEC-§4.2-03
- 출처: 명세 §4.2 — 위 점수 연산 코드에 대한 문단
- 영역: train
- 출처 차이: —
> 시계·헤드별 Top-K 병합.

### SPEC-§4.2-04
- 출처: 명세 §4.2 — 위 점수 연산 코드에 대한 문단
- 영역: train
- 출처 차이: PAPER-§5.1-08
> 낮은 표본/활성 날짜 수 필터, 후보별 fold hold-in/confirm 분할 및 다중 탐색의 과적합 관리.

### SPEC-§4.2-05
- 출처: 명세 §4.2 — 위 점수 연산 코드에 대한 문단
- 영역: train, general
- 출처 차이: —
> 위 코드는 핵심 예시이며 전체 프로덕션 패키지/학습 실행 결과가 아니다.

### SPEC-§5-01
- 출처: 명세 §5
- 영역: train
- 출처 차이: PAPER-§5.2-08
> 고정 값 기저는 일자×변수×기저 차원으로 캐싱한다.

### SPEC-§5-02
- 출처: 명세 §5
- 영역: train
- 출처 차이: —
> 윈도우는 인덱스/stride view 또는 batch gather; materialized 전체 입력 복제 금지.

### SPEC-§5-03
- 출처: 명세 §5
- 영역: train
- 출처 차이: PAPER-§5.2-08
> 학습 가능한 encoder projection, gate, 미분 결과는 파라미터 변경 시 무효화.

### SPEC-§5-04
- 출처: 명세 §5
- 영역: train
- 출처 차이: —
> fold ID, timestamp, source vintage, feature manifest, scaler/basis version, dtype, 코드 해시로 캐시 키 생성.

### SPEC-§5-05
- 출처: 명세 §5
- 영역: train, data
- 출처 차이: —
> 공통 거시자료는 동일 cutoff/변환일 때만 종목 간 공유.

### SPEC-§5-06
- 출처: 명세 §5 — 표 행, 표 머리 `| 예시 | 이론적 규모 |`
- 영역: train
- 출처 차이: PAPER-§5.2-02
> | p=40, L=120의 2차 변수·lag 조합 | C(40,2)×120² = 11,232,000 |

### SPEC-§5-07
- 출처: 명세 §5 — 표 행, 표 머리 `| 예시 | 이론적 규모 |`
- 영역: train
- 출처 차이: PAPER-§5.2-03
> | 시차 기저 q=6의 조합 | C(40,2)×6² = 28,080 (400배 축소) |

### SPEC-§5-08
- 출처: 명세 §5 — 표 행, 표 머리 `| 예시 | 이론적 규모 |`
- 영역: train
- 출처 차이: PAPER-§5.2-04
> | N=2,500, p=40, 값 기저 d_b=8, 윈도우 FP32 복제 | 384 MB |

### SPEC-§5-09
- 출처: 명세 §5 — 표 행, 표 머리 `| 예시 | 이론적 규모 |`
- 영역: train
- 출처 차이: PAPER-§5.2-05 (논문은 "약 120배 규모 감소"를 덧붙임)
> | 일자별 FP32 고정 기저 | 3.2 MB |

### SPEC-§5-10
- 출처: 명세 §5 — 표 행, 표 머리 `| 예시 | 이론적 규모 |`
- 영역: train
- 출처 차이: PAPER-§3.2-03 (논문 §5.2 표에는 이 행이 없고 §3.2 본문에 같은 수치)
> | 40개 변수의 2/3/4차 조합 | 780 / 9,880 / 91,390 |

### SPEC-§5-11
- 출처: 명세 §5 — 표 행, 표 머리 `| 예시 | 이론적 규모 |`
- 영역: train
- 출처 차이: PAPER-§5.2-06
> | pL=4,800 전체 Hessian FP32 | 92.16 MB/시점·시계 |

### SPEC-§5-12
- 출처: 명세 §5 — 표 행, 표 머리 `| 예시 | 이론적 규모 |`
- 영역: train
- 출처 차이: PAPER-§5.2-06
> | 5개 시계 전체 Hessian | 460.8 MB/시점 |

### SPEC-§5-13
- 출처: 명세 §5
- 영역: train
- 출처 차이: PAPER-§5.2-07 (논문은 실측 속도나 파라미터 감소율이 아님을 명시)
> MB는 십진, N을 윈도우 수와 관측일 수로 근사; 경계, gradient, optimizer, encoder 차원, I/O 제외.

### SPEC-§5-14
- 출처: 명세 §5
- 영역: train
- 출처 차이: PAPER-§8.2-02
> 실제 속도·VRAM 절감은 profiler로 측정.

### SPEC-§5-15
- 출처: 명세 §5
- 영역: train, model
- 출처 차이: PAPER-§5.2-09
> 캐시와 벡터화는 수치 parity 확보 시 표현력을 보존하지만, 낮은 rank/lag basis 및 희소 탐색은 표현력 손실 가능.

### SPEC-§5-16
- 출처: 명세 §5 — **Temporal racing** 문단
- 영역: train
- 출처 차이: PAPER-§5.3-01, PAPER-§5.3-02 (명세는 최소 2개 창, 4개 후보, 저 epoch/작은 rank, 상위 2개를 구체화)
> **Temporal racing**: 서로 다른 변동 국면을 포함하는 최소 2개 사전 정의 개발 창에서 4개 후보를 저 epoch/작은 rank로 평가; 상위 2개와 경계 후보(사전 예산 규칙)는 전체 예산/다른 개발 창으로 진출.

### SPEC-§5-17
- 출처: 명세 §5 — **Temporal racing** 문단
- 영역: train
- 출처 차이: —
> 동일 기저·rank이면 checkpoint 연장, 아니면 full 재학습.

### SPEC-§5-18
- 출처: 명세 §5 — **Temporal racing** 문단
- 영역: train, eval
- 출처 차이: PAPER-§5.3-03 (명세는 무작위 재확인과 Spearman 측정을 구체화)
> 탈락 후보는 일부 무작위 재확인하여 누락률·저/고충실도 순위 Spearman을 측정.

### SPEC-§5-19
- 출처: 명세 §5 — **Temporal racing** 문단
- 영역: train, eval
- 출처 차이: PAPER-§5.3-04
> Full/T-Lite 동일 데이터·fold·seed·평가 지표 비교.

### SPEC-§5-20
- 출처: 명세 §5 — **Temporal racing** 문단
- 영역: eval
- 출처 차이: PAPER-§7.2-07, SPEC-§9-08
> 성능의 비열등 마진 및 비용 목표는 확증 test 전 결정(수치 임의 확정 금지).

### SPEC-§6.1-01
- 출처: 명세 §6.1
- 영역: xai
- 출처 차이: 논문 p.7 수식 μ_{t,h}=b_h+Σ_S F_{S,h}(X_S)+G_h(X)
> 분해 가능한 location output f=μ=b+Σ_S F_S(X_S)+G(X). context G를 명시적으로 ledger에 포함한다.

### SPEC-§6.1-02
- 출처: 명세 §6.1
- 영역: xai
- 출처 차이: —
> 고정 절편 또는 정상/유사 시장 이력 Q_eval에 대한 기준값 F_{S,0} 사용(동일 참조 내에서만 비교).

### SPEC-§6.1-03
- 출처: 명세 §6.1
- 영역: xai
- 출처 차이: 논문 p.7 수식은 D_{S,t,h}=F_{S,h}(X_S)−F_{S,h,0}, TLIC_{S,t,h}=D_{S,t,h}로 첨자 t,h를 명시
> D_S=F_S(X_S)-F_{S,0},\qquad \mathrm{TLIC}_{S,t,h}=D_S,

### SPEC-§6.1-04
- 출처: 명세 §6.1
- 영역: xai
- 출처 차이: 논문 p.7 수식은 D_{S,t,h}와 D_ctx로 표기
> \mathrm{TLFC}_{j,t,h}=\sum_{S:j\in S}D_S/|S|,\qquad
> \mu-\mu_0=\sum_j\mathrm{TLFC}_{j,t,h}+D_{context}.

### SPEC-§6.1-05
- 출처: 명세 §6.1
- 영역: xai
- 출처 차이: PAPER-§6.1-04
> 맥락 항을 실제 support 변수 집합으로 정제하면 해당 집합에 배분할 수 있다. 그 전에는 별도 ledger로 표시해 기본 pair에 gate 기여를 무조건 반씩 나누지 않는다.

### SPEC-§6.1-06
- 출처: 명세 §6.1
- 영역: xai
- 출처 차이: PAPER-§6.1-05 (논문은 "균등 배분"과 "conditional SHAP 일반형"으로 표현)
> Q=⊗Q_j와 pure ANOVA 조건, context 전체 처리 등 가정이 충족될 때 해당 경로 그룹의 independent interventional Shapley와 일치한다. Conditional SHAP 또는 비선형 결합 출력에서 일반적으로 일치하지 않는다.

### SPEC-§6.1-07
- 출처: 명세 §6.1
- 영역: xai
- 출처 차이: PAPER-§6.1-06
> log-scale에도 별도 LFC/LIC 적용: risk 기여는 로그 scale 단위.

### SPEC-§6.2-01
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: 논문 p.7 수식(TCFS, TCSI)과 동일
> \mathrm{TCFS}_{j,\ell,t,h}=\frac{\partial\mu_{t,h}}{\partial x_{t-\ell,j}},\qquad
> \mathrm{TCSI}_{jk,t}^{(h)}(\ell,m)=\frac{\partial^2\mu_{t,h}}{\partial x_{t-\ell,j}\partial x_{t-m,k}}.

### SPEC-§6.2-02
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: PAPER-§6.2-02 (논문은 lag, 예측 시계를 기록 항목으로 추가)
> 표준화 좌표/원단위, 미분 대상 μ와 s, 국면 게이트의 frozen vs full derivative 를 명시.

### SPEC-§6.2-03
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: PAPER-§6.2-02 (논문은 중앙 혼합차분과 자동미분을 비교한다고 명시)
> 비매끄러운 모델 비교는 동일 표준화 크기 δ_j,δ_k에서 중앙 혼합차분:

### SPEC-§6.2-04
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: 논문 p.7 수식(H^FD)과 동일
> H^{FD}_{jk}=\frac{f_{++}-f_{+-}-f_{-+}+f_{--}}{4\delta_j\delta_k}.

### SPEC-§6.2-05
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: PAPER-§6.2-03
> 각 perturbation이 결합 지원 영역 내인지 검사.

### SPEC-§6.2-06
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: PAPER-§6.2-03
> 입력 가격→이동평균·수익률·변동성 등 일관된 경로를 변경한 sensitivity는 파생 입력의 독립 변화와 구분한다.

### SPEC-§6.2-07
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: PAPER-§6.2-03
> 시간 순서·거래 가능성 검증, 불가능한 시나리오는 NA 처리.

### SPEC-§6.2-08
- 출처: 명세 §6.2
- 영역: xai, general
- 출처 차이: —
> 시간축 전체의 임의 셀 독립 조작은 실제 시장 개입이 아니며 설명 결과도 인과효과가 아니다.

### SPEC-§6.2-09
- 출처: 명세 §6.2
- 영역: xai
- 출처 차이: PAPER-§6.2-04
> lag-wise LIC는 선형 명시적 basis 모델에서만 세부 항을 정확히 전개할 수 있다. 단순 pooled encoder의 gradient를 exact lag contribution으로 mislabeled하지 않는다.

### SPEC-§6.3-01
- 출처: 명세 §6.3
- 영역: xai, serving, web
- 출처 차이: 논문 p.7 수식은 D_S^{price}만 제시하고 P̂^{(.5)}_{t+h} 합산식은 없음
> D_S^{price}=P_t\frac{\exp\mu-\exp\mu_0}{\mu-\mu_0}D_S,
> \qquad \widehat P_{t+h}^{(.5)}=P_t e^{\mu_0}+\sum_S D_S^{price}+D_{context}^{price}.

### SPEC-§6.3-02
- 출처: 명세 §6.3
- 영역: xai, web
- 출처 차이: PAPER-§6.3-01 (논문은 기준 가격과 모든 항의 합 보존을 명시)
> Δμ=0은 도함수로 연속 확장. 기준과 단위를 명시.

### SPEC-§6.3-03
- 출처: 명세 §6.3
- 영역: xai
- 출처 차이: PAPER-§6.3-02 (논문은 "고유 인과효과는 아니다"를 추가)
> 상승 확률/분위수는 μ,s 등 비선형 결합에 대한 헤드 공간의 직선경로 적분(또는 두 경로의 대칭 배분)으로 완전성을 계산할 수 있으나 이는 선택한 배분 규칙이며 순수 ANOVA가 아니다.

### SPEC-§6.3-04
- 출처: 명세 §6.3
- 영역: xai
- 출처 차이: —
> ν가 동적으로 변하면 경로에도 포함.

### SPEC-§6.3-05
- 출처: 명세 §6.3
- 영역: xai, web
- 출처 차이: PAPER-§6.3-01
> 가격 설명은 동일 기준 가격·기업행동 정의에서만 수행.

### SPEC-§6.3-06
- 출처: 명세 §6.3
- 영역: xai, web, general
- 출처 차이: PAPER-§6.3-02
> 결과는 금융 예측 함수 설명이지 시장 인과 설명이 아님.

### SPEC-§6.4-01
- 출처: 명세 §6.4 — 운영 정책 목록 항목
- 영역: xai, serving
- 출처 차이: PAPER-§6.3-03
> 모든 종목·시점·시계: 기준값, μ/s, T-LFC, 주요 T-LIC와 나머지 합, context ledger, model/ref version 저장.

### SPEC-§6.4-02
- 출처: 명세 §6.4 — 운영 정책 목록 항목
- 영역: xai, serving
- 출처 차이: —
> CFS: 표준 lag bucket별 집계 및 조회 시 상세 도함수.

### SPEC-§6.4-03
- 출처: 명세 §6.4 — 운영 정책 목록 항목
- 영역: xai, serving
- 출처 차이: PAPER-§6.3-03 (명세는 일부 고정 평가 표본에서 전체 쌍 검사를 추가)
> T-CSI: 선택된 변수 쌍/lag grid 또는 on-demand. 일부 고정 평가 표본에서는 전체 쌍을 검사해 링크·게이트 유발 교차효과 누락 방지.

### SPEC-§6.4-04
- 출처: 명세 §6.4 — 운영 정책 목록 항목
- 영역: xai, eval
- 출처 차이: —
> 모형별 정확도(재구성 오차)와 설명 복원·안정성(정답 DGP, 재학습, 시장 국면)을 분리. FP32/FP64 허용 오차는 스케일에 맞춰 설정.

### SPEC-§6.4-05
- 출처: 명세 §6.4 — 운영 정책 목록 다섯째 항목
- 영역: xai, eval
- 출처 차이: PAPER-§8.1-12
> 독립 지표/실제 결합분포 참조 및 공통 Q_eval에서 시드·fold 간 설명 비교.

### SPEC-§6.4-06
- 출처: 명세 §6.4 — 운영 정책 목록 다섯째 항목
- 영역: xai, web
- 출처 차이: PAPER-§6.3-04, SPEC-§8.3-08
> 정확한 해석을 허용하지 않는 국면은 '불확실/표본 부족'으로 표시.

### SPEC-§6.4-07
- 출처: 명세 §6.4 — 운영 정책 목록 여섯째 항목
- 영역: xai, eval
- 출처 차이: PAPER-§7.1-14
> SHAP 비교는 동일 예측함수, 참조, 단위, perturbation budget으로 고정 모델에 한정.

### SPEC-§6.4-08
- 출처: 명세 §6.4 — 운영 정책 목록 여섯째 항목
- 영역: xai
- 출처 차이: —
> TreeSHAP보다 항상 빠르다고 가정하지 않는다.

### SPEC-§7-01
- 출처: 명세 §7 — **Panel 학습 우선:** 문단
- 영역: model, train
- 출처 차이: PAPER-§2.3-01 (논문 p.3 수식 ŷ_{a,t,h}=F_θ(X_{a,t},e_a,h))
> **Panel 학습 우선:** F_θ(X_{a,t},e_a,h), asset/sector embedding이나 학습된 조건부 편차.

### SPEC-§7-02
- 출처: 명세 §7 — **Panel 학습 우선:** 문단
- 영역: data, eval
- 출처 차이: PAPER-§2.3-02 (명세는 120일 horizon 윈도우의 강한 중첩을 추가)
> 삼성전자만 15년×약 250일=3,750행(명목); 120일 horizon 윈도우는 강한 중첩.

### SPEC-§7-03
- 출처: 명세 §7 — **Panel 학습 우선:** 문단
- 영역: eval
- 출처 차이: PAPER-§2.3-03
> 다종목 관측치 수 증가가 독립 표본 수 증가와 동일하지 않음.

### SPEC-§7-04
- 출처: 명세 §7 — **Panel 학습 우선:** 문단
- 영역: data, eval
- 출처 차이: PAPER-§2.3-04 (명세는 공유 유니버스/상장폐지 처리를 추가)
> 공유 유니버스/상장폐지 처리 및 공통 달력 분할 필수.

### SPEC-§7-05
- 출처: 명세 §7 — **Panel 학습 우선:** 문단
- 영역: eval
- 출처 차이: PAPER-§2.3-04
> 단일 vs panel 및 미관측 종목 holdout 비교.

### SPEC-§7-06
- 출처: 명세 §7 — **Panel 학습 우선:** 문단
- 영역: data, train
- 출처 차이: PAPER-§2.3-05 (명세는 20/50/100 단계와 메모리 조건을 구체화)
> 종목 수 20/50/100은 데이터 확보 및 메모리에 따라 진행.

### SPEC-§7-07
- 출처: 명세 §7 — **Panel 학습 우선:** 문단
- 영역: train
- 출처 차이: PAPER-§8.2-01
> GPU 12GB에 맞춰 batch 32~128/gradient accumulation 및 profiling.

### SPEC-§7-08
- 출처: 명세 §7 — **Distillation:** 문단
- 영역: train
- 출처 차이: PAPER-§7.1-03
> **Distillation:** 기준 모델의 미래 누수 없는 teacher 예측으로 location/분포 목적의 KD 보조 손실(사전 명시)을 비교.

### SPEC-§7-09
- 출처: 명세 §7 — **Distillation:** 문단
- 영역: serving, train
- 출처 차이: —
> 추론에서는 T-CHIN만 사용하되 교사 없는 학습과 독립 표기.

### SPEC-§7-10
- 출처: 명세 §7 — **Hybrid:** 문단
- 영역: model, train
- 출처 차이: PAPER-§7.1-03 (논문 p.8 수식 μ_{t,h}=μ̂^{base}_{t,h}+λ_hΔμ^{TCHIN}_{t,h})
> **Hybrid:** μ=μ_base+λ_h Δμ_TCHIN. 과거만 학습한 base의 OOF 예측을 보정 학습에 사용.

### SPEC-§7-11
- 출처: 명세 §7 — **Hybrid:** 문단
- 영역: train, serving
- 출처 차이: PAPER-§7.1-05
> 냉시작/학습-서빙 간 분포 차이 점검, λ는 개발 창에서 고정.

### SPEC-§7-12
- 출처: 명세 §7 — **Hybrid:** 문단
- 영역: xai
- 출처 차이: PAPER-§7.1-04
> 강력한 black box가 있는 경우 전체 LFC가 아닌 CHIN correction ledger만 내재적 설명; base 설명은 별도.

### SPEC-§7-13
- 출처: 명세 §7 — **Hybrid:** 문단
- 영역: eval
- 출처 차이: —
> 기본 모델, 단순 ensemble, hybrid, pure를 동등한 데이터·계산 예산으로 비교.

### SPEC-§7-14
- 출처: 명세 §7 — **Hybrid:** 문단
- 영역: eval, general
- 출처 차이: PAPER-§7.1-06, PAPER-§초록-17
> 단순 baseline이 더 좋으면 baseline을 채택하는 것도 정당한 결과.

### SPEC-§7-15
- 출처: 명세 §7 — 보조 transition head 문단
- 영역: model
- 출처 차이: —
> 미래 변수들 자체의 동적 전이를 학습하려면 별도 보조 transition head를 선택 가능(예: 다음날 여러 지표 수익률).

### SPEC-§7-16
- 출처: 명세 §7 — 보조 transition head 문단
- 영역: data, model
- 출처 차이: PAPER-§2.1-06
> 미래 외생변수의 실제 관측값을 예측 입력에 사용하지 않으며 장기 recursive rollout은 기본 방식으로 채택하지 않는다.

### SPEC-§7-17
- 출처: 명세 §7 — 보조 transition head 문단
- 영역: eval
- 출처 차이: —
> 직접 multi-horizon 예측과 비교하여 negative transfer 검증.

### SPEC-§8.1-01
- 출처: 명세 §8.1 — 분할과 선택 목록 첫째 항목
- 영역: eval, train
- 출처 차이: PAPER-§7.2-02
> 시간순 expanding/rolling로 훈련 → 내부 탐색(D) → 확인(D) → 미사용 확증(P).

### SPEC-§8.1-02
- 출처: 명세 §8.1 — 분할과 선택 목록 첫째 항목
- 영역: data, train
- 출처 차이: PAPER-§7.2-03
> 학습 시점 t에서 사용 가능한 레이블은 t+h가 cutoff 이전에 끝나는 경우뿐.

### SPEC-§8.1-03
- 출처: 명세 §8.1 — 분할과 선택 목록 첫째 항목
- 영역: data, train
- 출처 차이: PAPER-§7.2-03
> 최대 horizon 기준 purge 또는 horizon별 명시적 마스크.

### SPEC-§8.1-04
- 출처: 명세 §8.1 — 분할과 선택 목록 첫째 항목
- 영역: eval
- 출처 차이: PAPER-§7.2-02
> 하이퍼파라미터·데이터 선택 후 P 잠금.

### SPEC-§8.1-05
- 출처: 명세 §8.1 — 분할과 선택 목록 둘째 항목
- 영역: data, eval
- 출처 차이: PAPER-§7.2-01
> 날짜 교집합·거래일/시장 기준시각 통제.

### SPEC-§8.1-06
- 출처: 명세 §8.1 — 분할과 선택 목록 둘째 항목
- 영역: eval
- 출처 차이: PAPER-§7.2-04
> 겹치는 long-horizon 타깃은 독립 IID로 취급 금지.

### SPEC-§8.1-07
- 출처: 명세 §8.1 — 분할과 선택 목록 둘째 항목
- 영역: eval
- 출처 차이: PAPER-§7.2-04
> 날짜 블록 bootstrap/HAC 및 종목-일 의존성 고려.

### SPEC-§8.1-08
- 출처: 명세 §8.1 — 분할과 선택 목록 둘째 항목
- 영역: eval
- 출처 차이: PAPER-§7.2-04 (논문은 민감도 분석으로 표현)
> 비중첩 horizon 평가도 보조 보고; block length 민감도 평가.

### SPEC-§8.1-09
- 출처: 명세 §8.1 — 분할과 선택 목록 셋째 항목
- 영역: eval
- 출처 차이: PAPER-§7.2-05 (논문은 Directional Accuracy/MCC와 PIT를 추가로 예측 시계별 기록, 논문 p.8의 R²_OOS 수식은 분모 기준을 ŷ^{base}로 표기)
> 사전 결정 primary(예: 1일/60일/120일의 역사 평균 대비 OOS R²와 NLL을 horizon별 보고); MAE/RMSE/CRPS/coverage 보조.

### SPEC-§8.1-10
- 출처: 명세 §8.1 — 분할과 선택 목록 셋째 항목
- 영역: eval
- 출처 차이: —
> 여러 시계의 raw loss 단순 평균은 단위/스케일 차이를 왜곡할 수 있으므로 비교 기준과 가중치를 고정.

### SPEC-§8.1-11
- 출처: 명세 §8.1 — 분할과 선택 목록 넷째 항목(거래 시뮬레이션)
- 영역: trading, eval
- 출처 차이: PAPER-§7.2-06 (명세는 수수료·거래량·시장 노출·MDD를 추가, 논문은 실제 체결 가능성을 명시)
> 거래 시뮬레이션은 체결 가능 시점·수수료·슬리피지·거래량과 turnover·시장 노출·MDD를 포함.

### SPEC-§8.1-12
- 출처: 명세 §8.1 — 분할과 선택 목록 넷째 항목(거래 시뮬레이션)
- 영역: trading, eval
- 출처 차이: PAPER-§7.2-06
> 포트폴리오 성과는 모델 예측 정확도와 별도로 평가.

### SPEC-§8.1-13
- 출처: 명세 §8.1 — 분할과 선택 목록 넷째 항목(거래 시뮬레이션)
- 영역: trading, general
- 출처 차이: PAPER-§7.2-08
> 이는 모형 연구용 검증이며 투자 수익 보장 아님.

### SPEC-§8.2-01
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval
- 출처 차이: PAPER-§7.1-08 (논문 P0은 XGB, DLinear, PatchTST 없이 LGBM lag, TCN, iTransformer, TimeXer로 나열, 명세는 동일 입력·cutoff·기간·horizon 조건을 명시)
> | P0 | Random walk, historical mean, Elastic Net, ARIMAX/VAR, GARCH-t, LGBM/XGB lag, DLinear/TCN, PatchTST/iTransformer/TimeXer | 강한 baseline, 동일 입력·cutoff·기간·horizon |

### SPEC-§8.2-02
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval, model
- 출처 차이: PAPER-§7.1-09 (논문은 P1–P2를 한 행으로 묶음)
> | P1 | Temporal Additive | 변수별 비선형 시간 효과 |

### SPEC-§8.2-03
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval, model
- 출처 차이: PAPER-§7.1-09 (명세는 lag rank 4/8/16을 명시, 논문은 저랭크 pair 및 rank별 비교)
> | P2 | Lag-aware CHIN, 기존 CHIN+lag features, lag rank 4/8/16 | 구조적 시차 효과의 추가 예측력 |

### SPEC-§8.2-04
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval, model
- 출처 차이: PAPER-§7.1-10 (논문은 시차 shape 복원을 명시)
> | P3 | P2+signed gate vs static, gate rank-shape | 국면 의존 효과·동적 시차 |

### SPEC-§8.2-05
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval, model
- 출처 차이: PAPER-§7.1-11 (명세는 Student-t vs MSE를 명시)
> | P4 | 완전 공유/독립/partial pooling, μ/s 분리 및 Student-t vs MSE | 다목적/분포 예측 |

### SPEC-§8.2-06
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval, train
- 출처 차이: PAPER-§7.1-12
> | P5 | Residual discovery vs dense 3차, 독립 고차 탐색 | 예측 개선 및 null 위양성 |

### SPEC-§8.2-07
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval, train
- 출처 차이: PAPER-§7.1-13 (논문은 단일/다종목(P1부터 병행), Pure/KD/Hybrid로 표기)
> | P6 | P2/P4 panel 비교, Pure/Distilled/Hybrid, Lite/Full | 데이터·구조·비용 효과 분리 |

### SPEC-§8.2-08
- 출처: 명세 §8.2 — 표 행, 표 머리 `| 단계 | 모델/실험 | 검증 목적 |`
- 영역: eval, xai
- 출처 차이: PAPER-§7.1-14
> | P7 | 고정 후보 XAI, refit, support 및 공통 SHAP 비교 | 설명 복원/안정성, 추가 cost |

### SPEC-§8.2-09
- 출처: 명세 §8.2 — P0–P7 표 바로 다음 문단
- 영역: eval
- 출처 차이: PAPER-§7.1-13
> Panel은 P1~P2부터 병행해 아키텍처와 데이터 효과를 혼동하지 않는다.

### SPEC-§8.2-10
- 출처: 명세 §8.2 — P0–P7 표 바로 다음 문단
- 영역: eval
- 출처 차이: —
> Full 복원은 이미 조기 탈락한 후보를 자동으로 회복하지 않음을 인지.

### SPEC-§8.2-11
- 출처: 명세 §8.2 — P0–P7 표 바로 다음 문단
- 영역: eval, train
- 출처 차이: —
> 최소 3개 seed는 pilot 기준; 확증 CI는 Monte Carlo 안정성 기반 반복수를 결정.

### SPEC-§8.2-12
- 출처: 명세 §8.2 — P0–P7 표 바로 다음 문단
- 영역: train
- 출처 차이: PAPER-§8.2-01
> RTX 4070 Ti 12GB 환경에서 먼저 프로파일링하고 GPU/벽시계 예산을 별도 설정한다.

### SPEC-§8.3-01
- 출처: 명세 §8.3
- 영역: eval
- 출처 차이: PAPER-§8.1-01 (명세는 fat-tail noise, 논문은 Student-t noise로 표기)
> 예시 생성 모델: 공통 latent factor Z, 시계열 자기상관, regime R_t의 past-only 상태, cross-lag와 비선형 함수, fat-tail noise.

### SPEC-§8.3-02
- 출처: 명세 §8.3 — "예시 생성 모델:" 다음 식
- 영역: eval
- 출처 차이: 논문 p.9 수식(y*)과 동일
> y_{t,h}^*=\beta_h^\top z_t+\sum_r a_{r,h}(R_t)u_{j,t-\ell_r}u_{k,t-m_r}
> +\delta_h\prod_{j\in S}v_{j,t-\ell_j}+\epsilon_{t,h}.

### SPEC-§8.3-03
- 출처: 명세 §8.3 — 합성 DGP 식 다음 문단
- 영역: eval
- 출처 차이: PAPER-§8.1-05, PAPER-§8.1-06, PAPER-§8.1-07, PAPER-§8.1-08, PAPER-§8.1-09 (명세는 독립 생성/상관 생성을 추가)
> 독립 생성/상관 생성, 시차 부호 전환, regime별 유효 lag 이동, 순수 고차 XOR 유사 및 국소 4차, 공통요인의 허위 관계, 미래 구조 변화, null을 분리.

### SPEC-§8.3-04
- 출처: 명세 §8.3 — 합성 DGP 식 다음 문단
- 영역: eval
- 출처 차이: PAPER-§8.1-02
> 중첩된 장기 타깃의 실제 평가용 합성 데이터는 1-step return 경로를 생성 후 누적하여 시계 일관성을 확보하는 버전도 포함.

### SPEC-§8.3-05
- 출처: 명세 §8.3 — 합성 DGP 식 다음 문단
- 영역: eval
- 출처 차이: PAPER-§8.1-03
> R²≈0.03 / 0.5는 기존 자료의 약/강신호 참고값으로 noise scale을 Monte Carlo 보정하며 실제 achieved signal 기록.

### SPEC-§8.3-06
- 출처: 명세 §8.3 — 합성 DGP 식 다음 문단
- 영역: eval, xai
- 출처 차이: PAPER-§8.1-11
> 정답 CSI가 0 근처이면 상관 대신 절대오차/null false positive.

### SPEC-§8.3-07
- 출처: 명세 §8.3 — 합성 DGP 식 다음 문단
- 영역: eval, xai
- 출처 차이: PAPER-§8.1-10, PAPER-§8.1-12 (논문은 부호 안정성, paired bootstrap과 refit 변동 분리를 추가, 명세는 복원 RMSE와 부호 정확도를 명시)
> known ground-truth LIC, CFS, CSI의 복원 RMSE, 부호 정확도, lag peak 위치, top-k Jaccard, 선택 빈도.

### SPEC-§8.3-08
- 출처: 명세 §8.3 — 합성 DGP 식 다음 문단
- 영역: xai, web
- 출처 차이: PAPER-§6.3-04, SPEC-§6.4-06
> 예측 성능이 좋더라도 설명이 불안정하면 사용자에게 정밀한 설명 수치 노출 제한.

### SPEC-§9-01
- 출처: 명세 §9 — "권장 모듈:"
- 영역: general, data, model, train, xai, eval, serving
- 출처 차이: —
> 권장 모듈:
> ```text
> src/tchin/
>   data/{calendar,point_in_time,features,dataset}.py
>   model/{temporal_basis,encoder,interactions,regime,heads}.py
>   train/{losses,discovery,walk_forward,racing}.py
>   xai/{ledger,sensitivity,support,reference}.py
>   evaluation/{forecast,calibration,bootstrap,backtest,synthetic}.py
>   serving/{predict,registry,monitoring}.py
> configs/{baseline,pure,lite,panel,hybrid}.yaml
> tests/{test_leakage,test_basis,test_ledger,test_gradients,test_parity}.py

### SPEC-§9-02
- 출처: 명세 §9 — "초기 설정:" 문단
- 영역: model, train
- 출처 차이: PAPER-§8.2-01 (논문은 L=60/120/250, rank=4/8/16, lag basis=4/8/16 범위의 경량 후보부터 프로파일링)
> 초기 설정: L=120, p=20~40개 그룹, B=32~128, lag basis 8, rank 8, shallow TCN 대조군, AdamW, μ/s 분리, ν_h 학습 전역 스칼라, 2차 기본.

### SPEC-§9-03
- 출처: 명세 §9 — "초기 설정:" 문단
- 영역: model, train
- 출처 차이: SPEC-§2.2-03
> 3차/4차는 신호 검증 후.

### SPEC-§9-04
- 출처: 명세 §9 — "초기 설정:" 문단
- 영역: train
- 출처 차이: PAPER-§8.2-02
> 조정 요구 없음: Full/Lite 모두 profiling.

### SPEC-§9-05
- 출처: 명세 §9 — "수용 기준:" 목록 › "누수 테스트:" 항목
- 영역: data, eval
- 출처 차이: PAPER-§8.2-05 (논문은 기저 완전성, 미분-차분 일치, cache parity를 정확성 테스트에 명시)
> 누수 테스트: available_at ≤ cutoff, label_end ≤ train cutoff. row/order 재현 및 fold cache 격리.

### SPEC-§9-06
- 출처: 명세 §9 — "수용 기준:" 목록 › "재현:" 항목
- 영역: general, eval
- 출처 차이: PAPER-§재현성-03
> 재현: config/hash/source snapshot/seed/clock/코드 버전, GPU warmup/sync, OOS 결과 manifest.

### SPEC-§9-07
- 출처: 명세 §9 — "수용 기준:" 목록 › "성능 우위:" 항목
- 영역: eval
- 출처 차이: PAPER-§7.2-07
> 성능 우위: 사전 정의 baseline 대비 독립 P에서 horizon별 개선 및 CI; 없으면 채택 보류.

### SPEC-§9-08
- 출처: 명세 §9 — "수용 기준:" 목록 › "성능 우위:" 항목(둘째 문장)
- 영역: eval
- 출처 차이: SPEC-§5-20, PAPER-§5.3-04
> Lite의 비열등 마진과 목표 비용은 개발 완료 전 사전 고정.

### SPEC-§9-09
- 출처: 명세 §9 — "수용 기준:" 목록 › "설명 완전성:" 항목
- 영역: xai, eval
- 출처 차이: PAPER-§6.1-07, PAPER-§8.2-05
> 설명 완전성: 모든 항 + baseline/context = prediction (허용 오차), reference 일치; 미저장 잔여합 유지.

### SPEC-§9-10
- 출처: 명세 §9 — "수용 기준:" 목록 › "운영:" 항목
- 영역: serving
- 출처 차이: PAPER-§8.2-04 (명세는 데이터 지연, GPU runtime을 추가, 논문은 model/reference version을 명시)
> 운영: daily batch inference, 데이터 지연·missing/stale rate·drift·실현 레이블 도착 후 calibration/GPU runtime 모니터링; failure 시 검증된 baseline fallback.

### SPEC-§9-11
- 출처: 명세 §9 — "수용 기준:" 목록 › "운영:" 항목(둘째 문장)
- 영역: serving, eval
- 출처 차이: PAPER-§8.2-04
> 1/60/120일 성과를 실제 도착 시간에 맞춰 분리 모니터링.

### SPEC-§10-01
- 출처: 명세 §10 — "내부 연구 초안" 목록
- 영역: general
- 출처 차이: —
> 내부 연구 초안 (새로운 T-CHIN 실험 아님):
> - CHIN v2 구위모델 논문초안, 2026-12-10.
> - CHIN v3.1-Lite: 계산 예산을 고려한 교사 없는 다목적 고차 상호작용 학습, 2026-12-13, 특히 §4~7.
> - CHIN-XAI: 맥락 의존적 고차 상호작용 모형의 내재적 설명과 경로별 기여도 분해, 2026-12-13, 표 1 및 §IV~VII.

### SPEC-§10-02
- 출처: 명세 §10 — "관련 연구" 목록
- 영역: general
- 출처 차이: —
> 관련 연구:
> 1. Gasparrini, A. (2014). Modeling exposure-lag-response associations with distributed lag non-linear models. Statistics in Medicine, 33, 881–899. https://doi.org/10.1002/sim.5963
> 2. Lengerich et al. (2020). Purifying Interaction Effects with the Functional ANOVA. AISTATS. https://proceedings.mlr.press/v108/lengerich20a.html
> 3. Gu, Kelly & Xiu (2020). Empirical Asset Pricing via Machine Learning. Review of Financial Studies. https://doi.org/10.1093/rfs/hhaa009
> 4. Yu et al. (2020). Gradient Surgery for Multi-Task Learning. NeurIPS. https://arxiv.org/abs/2001.06782
> 5. Li et al. (2018). Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization. JMLR 18. https://jmlr.org/papers/v18/16-558.html
> 6. Lim et al. (2021). Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting. https://arxiv.org/abs/1912.09363
> 7. Liu et al. (2024). iTransformer: Inverted Transformers Are Effective for Time Series Forecasting. https://arxiv.org/abs/2310.06625
> 8. Wang et al. (2024). TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables. https://arxiv.org/abs/2402.19072
> 9. Sundararajan et al. (2017). Axiomatic Attribution for Deep Networks. https://proceedings.mlr.press/v70/sundararajan17a.html

### SPEC-§10-03
- 출처: 명세 §10 — 맺음 문단(문서 끝 면책)
- 영역: general
- 출처 차이: PAPER-§8.3-04, PAPER-§재현성-01
> 본 문서는 구현 계획이다. 성능·설명 복원·계산 속도 우위는 실험으로 입증해야 하며, 모델의 논문 신규성 주장도 추가 문헌 검토가 필요하다.

### SPEC-§10-04
- 출처: 명세 §10 — 맺음 문단(문서 끝 면책)
- 영역: general
- 출처 차이: —
> 인용 연구는 방법론적 연결을 뒷받침하며 T-CHIN 자체의 검증 근거가 아니다.

### PAPER-§초록-01
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — 표지 부제
- 영역: general
- 출처 차이: SPEC-§0-01
> 연구 논문 초안 | 2026년 12월 18일 | 실험 전 연구 설계

### PAPER-§초록-02
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: general
- 출처 차이: —
> 금융 시계열의 예측은 약한 신호, 시변 관계, 이질적 시차 및 중첩된 장기 수익률 때문에 높은 표현력을 가진 모형에서도 불안정할 수 있다.

### PAPER-§초록-03
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: general, model
- 출처 차이: SPEC-§0-02
> 본 연구는 정형 데이터의 명시적 고차 상호작용 모형 CHIN을 다변량 시계열로 확장한 T-CHIN v2를 제안한다.

### PAPER-§초록-04
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: model
- 출처 차이: SPEC-§2.1-02, SPEC-§2.3-01
> 변수별 다중 스케일 값·시차 기저를 저랭크 공간에 투영하고, 시장 국면에 따른 signed gate로 상호작용의 부호와 유효 시차를 변화시킨다.

### PAPER-§초록-05
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: model
- 출처 차이: SPEC-§3.1-01, SPEC-§3.2-01
> 공유·시계별 부분 풀링과 조건부 Student-t 위치·스케일 헤드는 다중 예측 시계의 수익률과 위험을 함께 추정한다.

### PAPER-§초록-06
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: train, xai
- 출처 차이: SPEC-§4-02, SPEC-§5-16, SPEC-§6.1-04
> CHIN v3.1-Lite를 참고한 잔차 기반 희소 후보 탐색 및 다중 충실도 시간 검증은 계산 예산을 통제하며, CHIN-XAI를 확장한 경로별 기여와 시차 편미분은 설명을 제공한다.

### PAPER-§초록-07
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: eval, model
- 출처 차이: SPEC-§7-13
> 금융 응용의 예측력을 우선하여 다종목 공동 학습, 독립 모형, 증류 및 잔차 보정 혼합 모형을 비교한다.

### PAPER-§초록-08
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: data, eval
- 출처 차이: —
> 시점 정합성, 누수 방지, 종속 표본 평가와 합성 DGP의 상호작용 복원 실험을 설계한다.

### PAPER-§초록-09
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "국문 초록"
- 영역: general
- 출처 차이: SPEC-§10-03
> 본 초안은 신규 금융 실증이나 우수성을 주장하지 않는다.

### PAPER-§초록-10
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "Abstract"
- 영역: general, model
- 출처 차이: —
> We propose T-CHIN v2, a prediction-first extension of contextual higher-order interaction networks to financial time series.

### PAPER-§초록-11
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "Abstract"
- 영역: model
- 출처 차이: —
> Variable-wise temporal basis projections, low-rank lag interactions and regime-conditioned signed mixtures model nonlinear cross-variable dependencies.

### PAPER-§초록-12
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "Abstract"
- 영역: model
- 출처 차이: —
> Horizon-specific partially pooled location and scale heads produce marginal Student-t forecasts.

### PAPER-§초록-13
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "Abstract"
- 영역: train
- 출처 차이: SPEC-§5-15
> Residual-guided discovery, fold-safe caching and temporally robust multi-fidelity screening reduce computational burden without assuming that a smaller model preserves accuracy.

### PAPER-§초록-14
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "Abstract"
- 영역: xai
- 출처 차이: —
> An intrinsic explanation ledger separates additive contributions from lag-specific sensitivities and mixed effects.

### PAPER-§초록-15
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "Abstract"
- 영역: eval, data
- 출처 차이: —
> The study compares pure, distilled, panel and hybrid variants under point-in-time data contracts, purged walk-forward splits and synthetic recovery tests.

### PAPER-§초록-16
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "Abstract"
- 영역: general
- 출처 차이: —
> This manuscript specifies a research plan rather than reporting new empirical results.

### PAPER-§초록-17
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "설계의 핵심" 상자 › "연구 원칙" (항목명 다음 원칙)
- 영역: general, eval
- 출처 차이: SPEC-§0-03, SPEC-§7-14
> 예측 성능
> 독립 미래 기간의 성능을 우선하며 단순 기준 모형의 승리도 허용

### PAPER-§초록-18
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "설계의 핵심" 상자 › "연구 원칙" (항목명 다음 원칙)
- 영역: general, xai
- 출처 차이: SPEC-§0-07
> 설명력
> 완전성과 참조 의존성, 실제 효과 복원·안정성을 구분

### PAPER-§초록-19
- 출처: 논문 초록·설계의 핵심 상자 (p.1) — "설계의 핵심" 상자 › "연구 원칙" (항목명 다음 원칙)
- 영역: general, train
- 출처 차이: SPEC-§0-08, SPEC-§5-15
> 계산 효율
> 동일 함수의 캐싱과 표현력 제약의 효과를 분리 평가

### PAPER-§1-01
- 출처: 논문 §1 (p.2)
- 영역: general
- 출처 차이: —
> 금융시장에서 동일한 지표의 변화는 다른 변수의 상태, 관측 시점, 예측 시계에 따라 상이한 예측 신호가 될 수 있다.

### PAPER-§1-02
- 출처: 논문 §1 (p.2)
- 영역: general, data, model
- 출처 차이: —
> 종목·ETF·거시·원자재의 전체 이력을 이용하되 이러한 관계를 명시적 함수로 모델링하는 것이 본 연구의 목적이다.

### PAPER-§1-03
- 출처: 논문 §1 (p.2)
- 영역: general
- 출처 차이: —
> 예를 들어 엔비디아의 단기 수익률과 환율의 선행 변화가 삼성전자 미래 수익률에 미치는 교차 예측효과의 시차, 부호, 강도가 국면별로 달라질 수 있다.

### PAPER-§1-04
- 출처: 논문 §1 (p.2)
- 영역: general, xai
- 출처 차이: SPEC-§6.3-06
> 이는 검증할 가설이며 경제적 인과효과를 가정하지 않는다.

### PAPER-§1.1-01
- 출처: 논문 §1.1 (p.2)
- 영역: general, model
- 출처 차이: —
> CHIN v2는 중심화된 기저에 기반한 저랭크 주효과·고차 효과와 맥락 의존적 게이트를 사용한다 [1].

### PAPER-§1.1-02
- 출처: 논문 §1.1 (p.2)
- 영역: general, train
- 출처 차이: —
> v3.1-Lite는 도메인별 헤드, 캐싱, 잔차 기반 희소 탐색과 다중 충실도 후보 선별을 제안한다 [2].

### PAPER-§1.1-03
- 출처: 논문 §1.1 (p.2)
- 영역: general, xai
- 출처 차이: —
> CHIN-XAI는 기여도와 민감도를 분리하며 정확한 가법 회계 분해가 정답 효과 복원을 보장하지 않음을 지적한다 [3].

### PAPER-§1.1-04
- 출처: 논문 §1.1 (p.2) — 표 1 머리 행
- 영역: general
- 출처 차이: SPEC-§0-13
> 기존 합성 조건 (CHIN v2)
> E02 부호 정확도
> E02 혼합차분 상관
> E04a 혼합차분 상관

### PAPER-§1.1-05
- 출처: 논문 §1.1 (p.2) — 표 1 행, 표 머리 `기존 합성 조건 (CHIN v2) | E02 부호 정확도 | E02 혼합차분 상관 | E04a 혼합차분 상관`
- 영역: general
- 출처 차이: SPEC-§0-13 (명세는 E04a 값을 수록하지 않음)
> 강신호 (R²=0.5)
> 0.96
> 0.81
> 0.79

### PAPER-§1.1-06
- 출처: 논문 §1.1 (p.2) — 표 1 행, 표 머리 `기존 합성 조건 (CHIN v2) | E02 부호 정확도 | E02 혼합차분 상관 | E04a 혼합차분 상관`
- 영역: general
- 출처 차이: SPEC-§0-13 (명세는 E04a 값을 수록하지 않음)
> 약신호 (R²=0.03)
> 0.84
> 0.05
> 0.05

### PAPER-§1.1-07
- 출처: 논문 §1.1 (p.2) — 표 1 캡션
- 영역: general
- 출처 차이: SPEC-§0-14
> 표 1. CHIN-XAI 초안 [3] 표 1에 수록된 기존 야구 합성 실험 결과. T-CHIN 또는 신규 금융 결과가 아니다.

### PAPER-§1.1-08
- 출처: 논문 §1.1 (p.2)
- 영역: general, xai
- 출처 차이: SPEC-§0-15
> 위 차이는 약신호에서 설명의 회계적 충실성과 실제 상호작용 복원을 분리해야 한다는 근거다.

### PAPER-§1.1-09
- 출처: 논문 §1.1 (p.2)
- 영역: general, model
- 출처 차이: —
> 금융시계열은 일별 표본 수 및 중첩 타깃 때문에 고차 구조의 추정 분산이 클 수 있으므로 무조건적인 모수 증가보다 검증된 추가 예측 신호의 선택을 지향한다.

### PAPER-§1.2-01
- 출처: 논문 §1.2 (p.2) — 표 머리 행
- 영역: general
- 출처 차이: —
> 관련 계열
> T-CHIN과의 관계

### PAPER-§1.2-02
- 출처: 논문 §1.2 (p.2) — 표 행, 표 머리 `관련 계열 | T-CHIN과의 관계`
- 영역: general, model
- 출처 차이: —
> DLNM [4]
> 노출 값과 시차의 기저 곱을 통한 비선형 반응; 본 모형의 명시적 시차 구조와 연결

### PAPER-§1.2-03
- 출처: 논문 §1.2 (p.2) — 표 행, 표 머리 `관련 계열 | T-CHIN과의 관계`
- 영역: general, xai
- 출처 차이: —
> Functional ANOVA [5]
> 참조 측도 아래 하위·상위 차수 정제 및 식별성

### PAPER-§1.2-04
- 출처: 논문 §1.2 (p.2) — 표 행, 표 머리 `관련 계열 | T-CHIN과의 관계`
- 영역: general, eval
- 출처 차이: SPEC-§8.2-01
> TFT / iTransformer / TimeXer [9–11]
> 다중 시계, 변수 단위 및 외생변수 관계의 비교 기준

### PAPER-§1.2-05
- 출처: 논문 §1.2 (p.2) — 표 행, 표 머리 `관련 계열 | T-CHIN과의 관계`
- 영역: general, model
- 출처 차이: —
> 자산가격 ML [6]
> 종목 횡단면·시간축 학습과 비선형 설명변수 관계

### PAPER-§1.2-06
- 출처: 논문 §1.2 (p.2) — 표 행, 표 머리 `관련 계열 | T-CHIN과의 관계`
- 영역: general, train
- 출처 차이: —
> PCGrad / Hyperband [7,8]
> 과제 간 충돌 완화, 계산 예산에 따른 선택의 비교 원리

### PAPER-§1.2-07
- 출처: 논문 §1.2 (p.2)
- 영역: general, eval
- 출처 차이: —
> T-CHIN의 검증 가능한 기여 후보는 (i) 국면·시계별 명시적 시차 곱셈 효과, (ii) 약신호의 희소 후보 탐색과 부분 풀링, (iii) 예측과 설명의 동시 평가이다.

### PAPER-§1.2-08
- 출처: 논문 §1.2 (p.2)
- 영역: general
- 출처 차이: PAPER-§8.3-04
> Attention 계열도 복잡한 상호작용을 표현할 수 있으므로 표현 가능성 자체의 최초성이나 SOTA 우위를 주장하지 않는다.

### PAPER-§2.1-01
- 출처: 논문 §2.1 (p.3)
- 영역: data, model
- 출처 차이: SPEC-§1-02
> 자산 a, 거래일 t, 실제 예측 시점 τ, 과거 L일, 변수 그룹 p, 시계 집합 H={1,5,20,60,120}을 정의한다. 60·120 거래일은 약 3·6개월의 근사다.

### PAPER-§2.1-02
- 출처: 논문 §2.1 (p.3)
- 영역: data
- 출처 차이: SPEC-§1.2-02
- 수식: `T-CHIN_v2_논문_수식.md` — p.3 — 첫째 수식 (X, y)
> 모든 설명변수는 당시 이용 가능한 정보집합에 대한 가측 변수로 구성한다.

### PAPER-§2.1-03
- 출처: 논문 §2.1 (p.3)
- 영역: data
- 출처 차이: SPEC-§1-04
> 실제 feature 수는 그룹당 원시·파생 특징을 포함하므로 p와 다를 수 있다.

### PAPER-§2.1-04
- 출처: 논문 §2.1 (p.3)
- 영역: data
- 출처 차이: SPEC-§1-05
> P는 사전에 정의한 동일 가격 척도(조정 또는 명목 가격)로 한다.

### PAPER-§2.1-05
- 출처: 논문 §2.1 (p.3)
- 영역: data
- 출처 차이: SPEC-§1-05
> 기업행동이 있는 경우 조정가격 수익률과 명목 종가를 구분한다.

### PAPER-§2.1-06
- 출처: 논문 §2.1 (p.3)
- 영역: data, model
- 출처 차이: SPEC-§7-16
> 1일 수익률, 60·120일 누적 수익률을 직접 예측하며 외생변수 미래 관측을 입력으로 사용하지 않는다.

### PAPER-§2.1-07
- 출처: 논문 §2.1 (p.3) — 표 머리 행
- 영역: data
- 출처 차이: SPEC-§1.1-01
> 그룹
> 주요 후보
> 계약 및 주의점

### PAPER-§2.1-08
- 출처: 논문 §2.1 (p.3) — 표 행, 표 머리 `그룹 | 주요 후보 | 계약 및 주의점`
- 영역: data
- 출처 차이: SPEC-§1.1-01, SPEC-§1.1-02 (명세는 대상 종목과 동종 종목을 별도 행으로 두고 Micron, ASML 등을 추가)
> 자체/동종
> 삼성전자, 하이닉스, NVDA, AMD, TSMC
> OHLCV, 수익률, 수급; 거래소별 시각·휴장

### PAPER-§2.1-09
- 출처: 논문 §2.1 (p.3) — 표 행, 표 머리 `그룹 | 주요 후보 | 계약 및 주의점`
- 영역: data
- 출처 차이: SPEC-§1.1-03, SPEC-§1.1-04 (명세는 산업 ETF와 시장을 별도 행으로 두고 KOSDAQ 추가)
> ETF/시장
> SOXX, SMH, SOXL, SPY, QQQ, KOSPI
> 레버리지 일일 특성, 공통 시장요인

### PAPER-§2.1-10
- 출처: 논문 §2.1 (p.3) — 표 행, 표 머리 `그룹 | 주요 후보 | 계약 및 주의점`
- 영역: data
- 출처 차이: SPEC-§1.1-05 (명세는 VKOSPI, 2·10년 금리 및 스프레드를 추가)
> 거시 및 심리
> USD/KRW, DXY, VIX, 금리차, Fear & Greed
> 수준·차분·공개 시각·revision

### PAPER-§2.1-11
- 출처: 논문 §2.1 (p.3) — 표 행, 표 머리 `그룹 | 주요 후보 | 계약 및 주의점`
- 영역: data
- 출처 차이: SPEC-§1.1-06, SPEC-§1.1-07 (명세는 원자재와 펀더멘털/산업을 별도 행으로 두고 Brent, PER/PBR, EPS 전망, 수출 추가)
> 원자재/산업
> WTI, 금, 구리, DRAM, NAND, 실적
> 선물 롤 및 시점별 공시; 자료 확보 검증

### PAPER-§2.2-01
- 출처: 논문 §2.2 (p.3)
- 영역: data
- 출처 차이: SPEC-§1.2-03
> 한국 장 마감 직후 추론을 예로 들면 같은 날짜의 미국 종가가 아직 관측되지 않을 수 있다.

### PAPER-§2.2-02
- 출처: 논문 §2.2 (p.3)
- 영역: data
- 출처 차이: SPEC-§1.2-02, SPEC-§9-05
> 날짜 기준 단순 병합 대신 available_at ≤ cutoff인 자료를 사용한다.

### PAPER-§2.2-03
- 출처: 논문 §2.2 (p.3)
- 영역: data
- 출처 차이: SPEC-§1.2-01, SPEC-§1.2-04
> 관측시간·발표시간·vintage, 결측 mask, stale age를 함께 저장한다.

### PAPER-§2.2-04
- 출처: 논문 §2.2 (p.3)
- 영역: data, train
- 출처 차이: SPEC-§1.2-06
> 스케일·winsorization·기저·참조분포는 각 훈련 fold 안에서만 적합한다.

### PAPER-§2.2-05
- 출처: 논문 §2.2 (p.3)
- 영역: data
- 출처 차이: SPEC-§1.2-07
> 우량주만 사후 선별하는 생존자 편향과 기업행동, 발표값 수정의 누수를 점검한다.

### PAPER-§2.2-06
- 출처: 논문 §2.2 (p.3)
- 영역: data
- 출처 차이: SPEC-§1.2-09
> 데이터 커버리지·이용 권한은 착수 시 검증한다.

### PAPER-§2.3-01
- 출처: 논문 §2.3 (p.3)
- 영역: model
- 출처 차이: SPEC-§7-01
- 수식: `T-CHIN_v2_논문_수식.md` — p.3 — 둘째 수식 (ŷ = F_θ)
> e_a는 자산·산업의 조건부 표현이다.

### PAPER-§2.3-02
- 출처: 논문 §2.3 (p.3)
- 영역: data, eval
- 출처 차이: SPEC-§7-02
> 삼성전자 단일 종목의 15년 일별 데이터는 연 250거래일 가정 시 약 3,750 시점에 그친다.

### PAPER-§2.3-03
- 출처: 논문 §2.3 (p.3)
- 영역: eval
- 출처 차이: SPEC-§7-03
> 다종목 학습은 공유 구조 추정의 표본 효율을 높일 가능성이 있지만 시장 충격을 공유하므로 독립 표본 수와 동일하지 않다.

### PAPER-§2.3-04
- 출처: 논문 §2.3 (p.3)
- 영역: eval, data
- 출처 차이: SPEC-§7-04, SPEC-§7-05
> 공통 달력 단위 분할, 미관측 종목 및 단일·다종목 대조군으로 검증한다.

### PAPER-§2.3-05
- 출처: 논문 §2.3 (p.3)
- 영역: data, train
- 출처 차이: SPEC-§7-06
> 종목 수 증가는 가용 데이터에 따라 결정한다.

### PAPER-§3-01
- 출처: 논문 §3 (p.4) — 그림 1 도식 상자 텍스트
- 영역: model, train, xai
- 출처 차이: SPEC-§2-01
> 다변량 이력 X
> L × d, cutoff와 마스크
> 변수별 Temporal basis
> 고정 기저 캐시 · 저랭크 투영
> 국면 인코더 및 Signed gate
> pair 마스킹 · 동적 lag 혼합
> Temporal CHIN Core
> 주효과 · 저랭크 2차 · 희소 고차 상호작용
> 잔차 기반 탐색
> OOF · 훈련 전용
> 시계별 partial pooling 및 μ / log-scale 헤드
> 공유 효과 + 시계 특화 · Student-t 분포
> 다중 시계 출력
> 1 / 5 / 20 / 60 / 120 거래일
> T-CHIN-XAI
> LFC / LIC / CFS / CSI

### PAPER-§3-02
- 출처: 논문 §3 (p.4) — 그림 1 캡션
- 영역: train, serving
- 출처 차이: SPEC-§2-01 (명세 도식은 "학습 전용 OOF 의사잔차"로 표기)
> 그림 1. 가법 상호작용 학습, 시계별 헤드 및 설명 경로. 고차 후보 탐색은 훈련 전용이며 운영 추론에서 실행하지 않는다.

### PAPER-§3.1-01
- 출처: 논문 §3.1 (p.4)
- 영역: model
- 출처 차이: SPEC-§2.1-01
> 값 기저 b와 시차 기저 ψ를 적용하고 각 변수의 전체 이력을 개별 경로로 유지한다.

### PAPER-§3.1-02
- 출처: 논문 §3.1 (p.4)
- 영역: model, train
- 출처 차이: SPEC-§2.1-04
- 수식: `T-CHIN_v2_논문_수식.md` — p.4 — z, u 수식
> 비선형 단변량 기저는 학습 참조에서 중심화하고, 필요시 시간 투영 u도 경로 참조분포에서 중심화한다.

### PAPER-§3.1-03
- 출처: 논문 §3.1 (p.4)
- 영역: model, xai
- 출처 차이: SPEC-§2.1-05, SPEC-§2.1-06
> 고정 lag basis는 시차별 평활 구조 및 캐싱에 유리하고, 변수별 TCN/patch encoder는 복잡한 형태를 표현할 수 있으나 정확한 lag 기여 전개가 어려울 수 있다.

### PAPER-§3.1-04
- 출처: 논문 §3.1 (p.4)
- 영역: model
- 출처 차이: SPEC-§2.1-05
> 변수 인코더의 교차 혼합을 제한하면 최종 상호작용의 변수 그룹 정체성을 유지할 수 있다.

### PAPER-§3.2-01
- 출처: 논문 §3.2 (p.4)
- 영역: model
- 출처 차이: SPEC-§2.2-02
- 수식: `T-CHIN_v2_논문_수식.md` — p.4 — 2차 상호작용 수식 / p.4 — 3차 상호작용 수식
> 고밀도 lag 커널의 모든 원소를 모수화하지 않고 rank 성분의 곱으로 표현한다.

### PAPER-§3.2-02
- 출처: 논문 §3.2 (p.4)
- 영역: model, train
- 출처 차이: SPEC-§2.2-03
> 고차 후보는 기본 2차 효과 이후 잔차에서 추가한다.

### PAPER-§3.2-03
- 출처: 논문 §3.2 (p.4)
- 영역: model, train
- 출처 차이: SPEC-§5-10, SPEC-§2.2-03
> 40개 변수의 2·3·4차 조합은 780, 9,880, 91,390개이므로 전수 고차 탐색은 초기 기본값으로 사용하지 않는다.

### PAPER-§3.2-04
- 출처: 논문 §3.2 (p.4)
- 영역: model, eval
- 출처 차이: SPEC-§2.2-04
> rank 제약은 계산 비용을 줄이지만 실제 효과의 복잡한 lag shape를 놓칠 수 있어 Full 대조군을 둔다.

### PAPER-§3.3-01
- 출처: 논문 §3.3 (p.4)
- 영역: model, data
- 출처 차이: SPEC-§2.3-03
- 수식: `T-CHIN_v2_논문_수식.md` — p.4 — 국면 조건부 signed mixture 수식
> c는 cutoff 이전 시장 정보를 사용하고 현재 pair 및 그 파생경로를 마스킹한다.

### PAPER-§3.3-02
- 출처: 논문 §3.3 (p.4)
- 영역: model
- 출처 차이: SPEC-§2.3-02
> gate는 bounded tanh와 중심화를 이용한다.

### PAPER-§3.3-03
- 출처: 논문 §3.3 (p.4)
- 영역: model
- 출처 차이: SPEC-§2.3-04
> 여러 rank 성분의 혼합이 달라지면 반응의 유효 시차 형태도 달라진다.

### PAPER-§3.3-04
- 출처: 논문 §3.3 (p.4)
- 영역: model, xai
- 출처 차이: SPEC-§2.3-04
> 단일 스칼라 게이트의 크기·부호 변화만으로 동적 lag 형태를 주장하지 않는다.

### PAPER-§3.3-05
- 출처: 논문 §3.3 (p.4)
- 영역: xai
- 출처 차이: SPEC-§2.3-05
> 국면 보정항은 별도 설명 ledger로 추적한다.

### PAPER-§4.1-01
- 출처: 논문 §4.1 (p.5)
- 영역: model, eval
- 출처 차이: SPEC-§3.1-04
> 예측 시계마다 생성 메커니즘이 다를 수 있으므로 동일 효과의 완전 공유와 완전 분리를 비교한다.

### PAPER-§4.1-02
- 출처: 논문 §4.1 (p.5)
- 영역: model
- 출처 차이: SPEC-§3.1-03
> 공유 전역 효과와 시계별 특화 효과를 구성해 표본 부족을 완화한다.

### PAPER-§4.1-03
- 출처: 논문 §4.1 (p.5)
- 영역: model, train
- 출처 차이: SPEC-§3.1-03
- 수식: `T-CHIN_v2_논문_수식.md` — p.5 — β, Ω_H 수식 / p.5 — η 수식
> 독립 정규분포 prior에 대응하는 MAP 정칙화를 적용할 수 있다.

### PAPER-§4.2-01
- 출처: 논문 §4.2 (p.5)
- 영역: model
- 출처 차이: SPEC-§3.2-10
- 수식: `T-CHIN_v2_논문_수식.md` — p.5 — Student-t 분포 수식 / p.5 — ν_h, Var 수식
> 조건부 수익률과 위험의 설명변수 상호작용을 구분한다.

### PAPER-§4.2-02
- 출처: 논문 §4.2 (p.5)
- 영역: model, serving, web
- 출처 차이: SPEC-§3.2-03
> 예측 log-scale과 scale은 서로 다른 척도이며 σ는 표준편차가 아니다.

### PAPER-§4.2-03
- 출처: 논문 §4.2 (p.5)
- 영역: model, train
- 출처 차이: SPEC-§3.2-02
> 극단적 scale을 방지할 수치적 제약과 학습 안정성은 비교 실험한다.

### PAPER-§4.2-04
- 출처: 논문 §4.2 (p.5)
- 영역: train
- 출처 차이: SPEC-§3.2-09
- 수식: `T-CHIN_v2_논문_수식.md` — p.5 — ℓ_h 수식 / p.5 — C(ν) 수식 / p.5 — 𝓛 수식
> m은 유효 레이블 마스크, Ω_2·Ω_3는 차수별 수축, Ω_L은 lag 평활화, Ω_G는 gate 제약이다.

### PAPER-§4.2-05
- 출처: 논문 §4.2 (p.5)
- 영역: train
- 출처 차이: SPEC-§3.2-12
> 중첩 시계 타깃의 주변 우도 가중합은 결합 likelihood가 아닌 composite objective이다.

### PAPER-§4.2-06
- 출처: 논문 §4.2 (p.5)
- 영역: train, eval
- 출처 차이: SPEC-§3.2-11
> 점 예측 성능에 따라 MSE/Huber 보조 손실 및 독립 헤드를 비교한다.

### PAPER-§4.2-07
- 출처: 논문 §4.2 (p.5)
- 영역: train
- 출처 차이: SPEC-§3.2-14 (명세는 CAGrad도 명시하고 gradient cosine/norm 관측을 조건으로 구체화)
> 과제 간 실제 열화와 그래디언트 충돌이 동시에 나타날 때만 PCGrad 등 [7]을 후보로 추가한다.

### PAPER-§4.3-01
- 출처: 논문 §4.3 (p.5)
- 영역: serving, web
- 출처 차이: SPEC-§1-06, SPEC-§3.2-04
- 수식: `T-CHIN_v2_논문_수식.md` — p.5 — 가격 중앙값·상승확률 수식 / p.5 — 분위수 수식
> 가격 복원은 동일 가격 정의에서의 중앙값이다.

### PAPER-§4.3-02
- 출처: 논문 §4.3 (p.5)
- 영역: serving, web
- 출처 차이: SPEC-§3.2-05
> Student-t 로그수익률의 지수변환 기댓값은 일반적으로 유한하지 않으므로 이를 기대 종가로 표시하지 않는다.

### PAPER-§4.3-03
- 출처: 논문 §4.3 (p.5)
- 영역: serving, web
- 출처 차이: SPEC-§3.2-06
> 시계별 주변 분위수는 동시에 성립하는 경로 구간을 의미하지 않는다.

### PAPER-§4.3-04
- 출처: 논문 §4.3 (p.5)
- 영역: model, serving
- 출처 차이: SPEC-§3.2-06 (명세에는 별도 누적 증분 분포 연구 문장이 없음)
> 결합 경로가 필요하면 별도 누적 증분 분포를 연구한다.

### PAPER-§5.1-01
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: —
> 기본 모델에서 충분히 설명하지 못한 예측 신호를 중심으로 고차 상호작용을 탐색한다.

### PAPER-§5.1-02
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: SPEC-§4-01
- 수식: `T-CHIN_v2_논문_수식.md` — p.6 — 의사잔차 r_{t,h} 수식 / p.6 — φ_m, A_{m,h} 수식
> Student-t 위치 헤드의 음의 그래디언트는 다음과 같다.

### PAPER-§5.1-03
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: SPEC-§4-03 (논문은 gradient boosting과 유사한 규칙임을 명시)
> 점수는 gradient boosting과 유사한 근사 선별 규칙이며 검정 통계량이 아니다.

### PAPER-§5.1-04
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: SPEC-§4-04
> 관측 Student-t location Hessian은 큰 잔차에서 음수가 될 수 있으므로 그대로 Newton gain을 계산하지 않는다.

### PAPER-§5.1-05
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: SPEC-§4-04 (명세는 damped surrogate도 허용)
> 양의 Fisher 곡률 또는 개발 검증 개선으로 후보를 확인한다.

### PAPER-§5.1-06
- 출처: 논문 §5.1 (p.6)
- 영역: train, eval
- 출처 차이: SPEC-§4.1-02, SPEC-§4.1-06
> OOF 의사잔차를 구축하는 시간 블록과 후보 확인 블록을 분리하고 test를 선택에 사용하지 않는다.

### PAPER-§5.1-07
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: SPEC-§4.1-03
> Beam 탐색과 독립적인 3·4차 탐색(초기 예산 20% 예시)을 병행하여 순수 고차 구조를 놓칠 위험을 줄인다.

### PAPER-§5.1-08
- 출처: 논문 §5.1 (p.6)
- 영역: train, eval
- 출처 차이: SPEC-§4.1-04, SPEC-§4.2-04
> 후보별 최소 활성 날짜 수, 다른 국면의 재현성, 검증 개선을 점검한다.

### PAPER-§5.1-09
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: SPEC-§4.1-04
> 후보가 없는 결과도 허용한다.

### PAPER-§5.1-10
- 출처: 논문 §5.1 (p.6)
- 영역: train
- 출처 차이: SPEC-§4.1-05
> 선택한 함수는 전체 허용 훈련구간에서 재적합한다.

### PAPER-§5.2-01
- 출처: 논문 §5.2 (p.6) — 표 3 머리 행
- 영역: train
- 출처 차이: —
> 항목 (p=40, L=120 가정)
> 산술적 규모

### PAPER-§5.2-02
- 출처: 논문 §5.2 (p.6) — 표 3 행, 표 머리 `항목 (p=40, L=120 가정) | 산술적 규모`
- 영역: train
- 출처 차이: SPEC-§5-06
> 2차 lag 전수 조합
> 11,232,000

### PAPER-§5.2-03
- 출처: 논문 §5.2 (p.6) — 표 3 행, 표 머리 `항목 (p=40, L=120 가정) | 산술적 규모`
- 영역: train
- 출처 차이: SPEC-§5-07
> lag basis 6개 활용
> 28,080 (조합 공간 400배 축소)

### PAPER-§5.2-04
- 출처: 논문 §5.2 (p.6) — 표 3 행, 표 머리 `항목 (p=40, L=120 가정) | 산술적 규모`
- 영역: train
- 출처 차이: SPEC-§5-08
> 2,500일 × 40 × 8 × 120, FP32 윈도우 복제
> 384 MB

### PAPER-§5.2-05
- 출처: 논문 §5.2 (p.6) — 표 3 행, 표 머리 `항목 (p=40, L=120 가정) | 산술적 규모`
- 영역: train
- 출처 차이: SPEC-§5-09
> 일자별 고정 기저만 캐시
> 3.2 MB (약 120배 규모 감소)

### PAPER-§5.2-06
- 출처: 논문 §5.2 (p.6) — 표 3 행, 표 머리 `항목 (p=40, L=120 가정) | 산술적 규모`
- 영역: train
- 출처 차이: SPEC-§5-11, SPEC-§5-12
> 4,800차원 전체 Hessian, FP32
> 92.16 MB/시점·시계; 5시계 460.8 MB

### PAPER-§5.2-07
- 출처: 논문 §5.2 (p.6) — 표 3 캡션
- 영역: train
- 출처 차이: SPEC-§5-13
> 표 3. 십진 MB. 경계·중간 텐서·gradient/optimizer·I/O를 제외한 예시이며 실측 속도나 파라미터 감소율이 아니다.

### PAPER-§5.2-08
- 출처: 논문 §5.2 (p.6)
- 영역: train
- 출처 차이: SPEC-§5-01, SPEC-§5-03
> 원시 관측치의 고정 기저와 인덱스만 fold별 캐시하고 학습 가능한 투영이나 gate는 파라미터 변경 시 무효화한다.

### PAPER-§5.2-09
- 출처: 논문 §5.2 (p.6)
- 영역: train, model
- 출처 차이: SPEC-§5-15
> 동일 계산의 벡터화는 수치 parity가 유지되면 표현력 손실이 없으나, rank·기저 수·희소 후보 축소는 편향을 유발할 수 있다.

### PAPER-§5.3-01
- 출처: 논문 §5.3 (p.6)
- 영역: train
- 출처 차이: SPEC-§5-16
> Hyperband의 자원 배분 원리를 참고한다 [8].

### PAPER-§5.3-02
- 출처: 논문 §5.3 (p.6)
- 영역: train
- 출처 차이: SPEC-§5-16 (명세는 최소 2개 창, 4개 후보, 상위 2개로 구체화)
> 초기 후보를 서로 다른 2개 이상 개발 국면에서 저비용 평가하고 상위 후보·사전 정의 경계 후보만 전체 예산 평가한다.

### PAPER-§5.3-03
- 출처: 논문 §5.3 (p.6)
- 영역: train, eval
- 출처 차이: SPEC-§5-18
> 낮은 충실도 결과에 과도하게 의존하지 않도록 탈락 후보 일부를 재확인하고 순위 일치도와 누락을 기록한다.

### PAPER-§5.3-04
- 출처: 논문 §5.3 (p.6)
- 영역: train, eval
- 출처 차이: SPEC-§5-19, SPEC-§9-08
> Full의 표현력 이득과 Lite 비열등성, 실제 end-to-end 학습 및 탐색 비용을 각각 측정한다.

### PAPER-§6.1-01
- 출처: 논문 §6.1 (p.7)
- 영역: xai
- 출처 차이: SPEC-§2.3-07
> 고정 참조 측도를 변수별 전체 시계열 경로 Q_j의 곱으로 선택한다.

### PAPER-§6.1-02
- 출처: 논문 §6.1 (p.7)
- 영역: xai
- 출처 차이: SPEC-§2.3-07
> 각 경로 내부의 시간 의존성을 보존하되 변수 간 실제 상관을 제거한다.

### PAPER-§6.1-03
- 출처: 논문 §6.1 (p.7)
- 영역: xai
- 출처 차이: SPEC-§2.3-07
- 수식: `T-CHIN_v2_논문_수식.md` — p.7 — μ 분해 수식 / p.7 — D, TLIC 수식 / p.7 — TLFC 수식
> 순수 효과는 이 독립 참조 아래 정제된 경우에만 주장하며 실제 시장 결합분포의 직교성·인과성을 뜻하지 않는다 [5].

### PAPER-§6.1-04
- 출처: 논문 §6.1 (p.7)
- 영역: xai
- 출처 차이: SPEC-§2.3-08, SPEC-§6.1-05
> 맥락 보정을 단순 pair 기여에 합하지 않고 별도 항으로 남기거나 실제 지지 변수 집합별로 정제한다.

### PAPER-§6.1-05
- 출처: 논문 §6.1 (p.7)
- 영역: xai
- 출처 차이: SPEC-§6.1-06
> 고정된 독립 경로 참조 및 정확한 pure ANOVA 조건에서 해당 interventional Shapley 게임의 균등 배분과 일치하지만 conditional SHAP 일반형과는 다르다.

### PAPER-§6.1-06
- 출처: 논문 §6.1 (p.7)
- 영역: xai
- 출처 차이: SPEC-§6.1-07
> log-scale head에도 별도 기여도를 계산한다.

### PAPER-§6.1-07
- 출처: 논문 §6.1 (p.7)
- 영역: xai
- 출처 차이: SPEC-§9-09
> 기본 항과 context의 차이를 모두 포함해야 완전성이 성립한다.

### PAPER-§6.2-01
- 출처: 논문 §6.2 (p.7)
- 영역: xai
- 출처 차이: —
- 수식: `T-CHIN_v2_논문_수식.md` — p.7 — TCFS, TCSI 수식 / p.7 — H^FD 수식
> 기여도, 기울기 및 혼합 미분은 서로 다른 추정량이다.

### PAPER-§6.2-02
- 출처: 논문 §6.2 (p.7)
- 영역: xai
- 출처 차이: SPEC-§6.2-02, SPEC-§6.2-03
> 중앙 혼합차분과 자동미분을 비교하고 표준화 단위, lag, 예측 시계, 출력 헤드, 게이트 고정 여부를 기록한다.

### PAPER-§6.2-03
- 출처: 논문 §6.2 (p.7)
- 영역: xai
- 출처 차이: SPEC-§6.2-05, SPEC-§6.2-06, SPEC-§6.2-07
> 파생 변수는 원시 가격에서 일관되게 재계산해야 하며 관측 지지집합을 벗어난 perturbation은 NA로 한다.

### PAPER-§6.2-04
- 출처: 논문 §6.2 (p.7)
- 영역: xai
- 출처 차이: SPEC-§2.1-06, SPEC-§6.2-09
> 명시적 basis와 달리 pooled TCN의 gradient는 정확한 lag contribution이 아니다.

### PAPER-§6.3-01
- 출처: 논문 §6.3 (p.7)
- 영역: xai, serving, web
- 출처 차이: SPEC-§6.3-02, SPEC-§6.3-05
- 수식: `T-CHIN_v2_논문_수식.md` — p.7 — D_S^price 수식
> Δμ=0인 경우 도함수로 연속 확장하며 동일 가격·참조 정의에서 기준 가격과 모든 항의 합을 보존한다.

### PAPER-§6.3-02
- 출처: 논문 §6.3 (p.7)
- 영역: xai, web
- 출처 차이: SPEC-§6.3-03, SPEC-§6.3-06
> 상승 확률, 분위수 등 비선형 출력은 헤드 공간 경로 적분 또는 대칭 분해로 기여를 배분할 수 있으나 순수 ANOVA나 고유 인과효과는 아니다.

### PAPER-§6.3-03
- 출처: 논문 §6.3 (p.7)
- 영역: xai, serving
- 출처 차이: SPEC-§6.4-01, SPEC-§6.4-03
> T-LFC/주요 LIC 및 잔여합은 전수 저장하고 T-CSI는 선택된 쌍의 on-demand 계산을 기본으로 한다.

### PAPER-§6.3-04
- 출처: 논문 §6.3 (p.7)
- 영역: xai, web
- 출처 차이: SPEC-§6.4-06, SPEC-§8.3-08
> 설명 복원이 불안정하면 정확한 숫자 노출보다 집계·불확실 안내를 우선한다.

### PAPER-§7.1-01
- 출처: 논문 §7.1 (p.8)
- 영역: eval, model
- 출처 차이: SPEC-§0-09
> 독립 T-CHIN은 고유 구조의 예측성과 설명력을 검증한다.

### PAPER-§7.1-02
- 출처: 논문 §7.1 (p.8)
- 영역: train
- 출처 차이: SPEC-§0-12
> 금융 예측 성능을 우선할 경우 교사 독립성은 필수 제약이 아니다.

### PAPER-§7.1-03
- 출처: 논문 §7.1 (p.8)
- 영역: train, model
- 출처 차이: SPEC-§7-08, SPEC-§7-10
- 수식: `T-CHIN_v2_논문_수식.md` — p.8 — Hybrid 수식
> 시간순 OOF 교사 예측을 이용한 증류 모델과 기본 예측을 T-CHIN으로 보정하는 Hybrid를 별도 실험한다.

### PAPER-§7.1-04
- 출처: 논문 §7.1 (p.8)
- 영역: xai
- 출처 차이: SPEC-§7-12
> Hybrid의 내재적 설명은 보정 부분에 한정한다. 기본 모델의 전체 예측에 대한 설명은 별도 방법이 필요하다.

### PAPER-§7.1-05
- 출처: 논문 §7.1 (p.8)
- 영역: train, serving
- 출처 차이: SPEC-§7-11
> OOF 기반 보정 학습, 최종 base 재적합과의 분포 차이, λ의 개발 검증 설정을 확인한다.

### PAPER-§7.1-06
- 출처: 논문 §7.1 (p.8)
- 영역: eval, general
- 출처 차이: SPEC-§7-14
> 강한 baseline이 우수하면 해당 모델을 채택하는 것도 연구 결과다.

### PAPER-§7.1-07
- 출처: 논문 §7.1 (p.8) — 표 머리 행
- 영역: eval
- 출처 차이: SPEC-§8.2-01
> 실험
> 비교 및 확인

### PAPER-§7.1-08
- 출처: 논문 §7.1 (p.8) — 표 행, 표 머리 `실험 | 비교 및 확인`
- 영역: eval
- 출처 차이: SPEC-§8.2-01 (명세 P0은 XGB lag, DLinear, PatchTST를 추가하고 동일 입력·cutoff·기간·horizon 조건을 명시)
> P0 기준
> Random walk/역사 평균, Elastic Net, ARIMAX/VAR, GARCH-t, LGBM lag, TCN, iTransformer,
> TimeXer

### PAPER-§7.1-09
- 출처: 논문 §7.1 (p.8) — 표 행, 표 머리 `실험 | 비교 및 확인`
- 영역: eval, model
- 출처 차이: SPEC-§8.2-02, SPEC-§8.2-03 (명세는 P1, P2를 별도 행으로 두고 Lag-aware CHIN, lag rank 4/8/16을 명시)
> P1–P2 시간·시차
> Additive, CHIN+lag feature, 저랭크 pair 및 rank별 비교

### PAPER-§7.1-10
- 출처: 논문 §7.1 (p.8) — 표 행, 표 머리 `실험 | 비교 및 확인`
- 영역: eval, model
- 출처 차이: SPEC-§8.2-04 (명세는 gate rank-shape를 명시)
> P3 국면
> 정적 gate vs signed mixture, 시차 shape 복원

### PAPER-§7.1-11
- 출처: 논문 §7.1 (p.8) — 표 행, 표 머리 `실험 | 비교 및 확인`
- 영역: eval, model
- 출처 차이: SPEC-§8.2-05 (명세는 μ/s 분리 및 Student-t vs MSE로 표기)
> P4 다중 목적
> 완전 공유/독립/partial pooling; location·risk 및 Student-t

### PAPER-§7.1-12
- 출처: 논문 §7.1 (p.8) — 표 행, 표 머리 `실험 | 비교 및 확인`
- 영역: eval, train
- 출처 차이: SPEC-§8.2-06
> P5 고차
> dense 3차 vs 잔차 희소 탐색; 독립 고차 경로와 null

### PAPER-§7.1-13
- 출처: 논문 §7.1 (p.8) — 표 행, 표 머리 `실험 | 비교 및 확인`
- 영역: eval, train
- 출처 차이: SPEC-§8.2-07, SPEC-§8.2-09 (명세는 P2/P4 panel 비교, Pure/Distilled/Hybrid로 표기)
> P6 성능·비용
> 단일/다종목(P1부터 병행), Pure/KD/Hybrid, Full/Lite

### PAPER-§7.1-14
- 출처: 논문 §7.1 (p.8) — 표 행, 표 머리 `실험 | 비교 및 확인`
- 영역: eval, xai
- 출처 차이: SPEC-§8.2-08, SPEC-§6.4-07
> P7 설명
> 같은 모델/참조의 XAI 비교, refit, support, 비용

### PAPER-§7.2-01
- 출처: 논문 §7.2 (p.8)
- 영역: eval, data
- 출처 차이: SPEC-§8.1-05, SPEC-§8.2-01
> 모든 모델에서 동일한 정보집합, 예측 시점, 레이블 정의 및 달력을 제공한다.

### PAPER-§7.2-02
- 출처: 논문 §7.2 (p.8)
- 영역: eval, train
- 출처 차이: SPEC-§8.1-01, SPEC-§8.1-04
> Expanding/rolling dev 창에서 후보를 선택한 뒤 확증 기간을 잠근다.

### PAPER-§7.2-03
- 출처: 논문 §7.2 (p.8)
- 영역: data, train
- 출처 차이: SPEC-§1.2-08, SPEC-§8.1-02, SPEC-§8.1-03
> 학습 레이블 종료가 cutoff 이후인 행은 제외하거나 시계별 마스크한다.

### PAPER-§7.2-04
- 출처: 논문 §7.2 (p.8)
- 영역: eval
- 출처 차이: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08
> 동일 날짜의 종목 간 의존성 및 장기 레이블의 중첩 때문에 IID bootstrap을 사용하지 않고 날짜 블록 재표집, HAC 및 민감도 분석을 적용한다.

### PAPER-§7.2-05
- 출처: 논문 §7.2 (p.8) — R²_OOS 식 바로 다음 문장
- 영역: eval
- 출처 차이: SPEC-§8.1-09 (명세 primary는 OOS R²와 NLL, 보조는 MAE/RMSE/CRPS/coverage이며 Directional Accuracy/MCC와 PIT는 명세에 없음. 합집합으로 모두 시계별 기록)
- 수식: `T-CHIN_v2_논문_수식.md` — p.8 — R²_OOS 수식
> OOS R², MAE/RMSE, Directional Accuracy/MCC, NLL/CRPS, 구간 coverage/PIT를 예측 시계별로 기록한다.

### PAPER-§7.2-06
- 출처: 논문 §7.2 (p.8)
- 영역: trading, eval
- 출처 차이: SPEC-§8.1-11, SPEC-§8.1-12 (명세는 수수료·거래량·시장 노출·MDD를 추가)
> 거래비용·슬리피지·실제 체결 가능성·turnover를 반영한 경제 지표는 별도 검증한다.

### PAPER-§7.2-07
- 출처: 논문 §7.2 (p.8)
- 영역: eval
- 출처 차이: SPEC-§5-20, SPEC-§9-07, SPEC-§9-08
> 비용과 성능의 Pareto 비교, 사전 정의한 비열등 마진과 확증 절차를 사용한다.

### PAPER-§7.2-08
- 출처: 논문 §7.2 (p.8)
- 영역: trading, general
- 출처 차이: SPEC-§8.1-13
> 투자 수익을 보장하거나 실제 높은 R²를 전제하지 않는다.

### PAPER-§8.1-01
- 출처: 논문 §8.1 (p.9)
- 영역: eval
- 출처 차이: SPEC-§8.3-01 (명세는 fat-tail noise, 논문은 Student-t noise)
- 수식: `T-CHIN_v2_논문_수식.md` — p.9 — 합성 DGP 수식
> 공통 시장 요인, 자기상관, 변동성 국면, Student-t noise를 포함하되 구조적 정답을 생성 단계에서 기록한다.

### PAPER-§8.1-02
- 출처: 논문 §8.1 (p.9)
- 영역: eval
- 출처 차이: SPEC-§8.3-04
> 단기 수익률 경로를 먼저 생성한 후 누적하는 합성 조건으로 시계별 레이블의 중첩 및 일관성도 확인한다.

### PAPER-§8.1-03
- 출처: 논문 §8.1 (p.9)
- 영역: eval
- 출처 차이: SPEC-§8.3-05
> 기존 약·강신호 R²≈0.03/0.5는 참고 목표이며 실제 신호 수준을 Monte Carlo 보정 후 기록한다.

### PAPER-§8.1-04
- 출처: 논문 §8.1 (p.9) — 표 머리 행
- 영역: eval
- 출처 차이: SPEC-§8.3-03
> DGP 조건
> 검증 목표

### PAPER-§8.1-05
- 출처: 논문 §8.1 (p.9) — 표 행, 표 머리 `DGP 조건 | 검증 목표`
- 영역: eval, xai
- 출처 차이: SPEC-§8.3-03
> 시차별 부호 전환
> lag별 signed 효과, CFS 부호 및 T-CSI 오차

### PAPER-§8.1-06
- 출처: 논문 §8.1 (p.9) — 표 행, 표 머리 `DGP 조건 | 검증 목표`
- 영역: eval, xai
- 출처 차이: SPEC-§8.3-03
> 국면별 lag 이동
> 유효 lag peak와 gate 변화의 재현

### PAPER-§8.1-07
- 출처: 논문 §8.1 (p.9) — 표 행, 표 머리 `DGP 조건 | 검증 목표`
- 영역: eval, train
- 출처 차이: SPEC-§8.3-03
> 순수 고차 / 국소 4차
> 하위 신호가 약한 후보의 회수율

### PAPER-§8.1-08
- 출처: 논문 §8.1 (p.9) — 표 행, 표 머리 `DGP 조건 | 검증 목표`
- 영역: eval
- 출처 차이: SPEC-§8.3-03
> 공통 요인 / null
> 허위 교차효과 및 위양성 통제

### PAPER-§8.1-09
- 출처: 논문 §8.1 (p.9) — 표 행, 표 머리 `DGP 조건 | 검증 목표`
- 영역: eval, xai
- 출처 차이: SPEC-§8.3-03
> 미래 관계 변화
> 성능 및 설명의 out-of-time 안정성

### PAPER-§8.1-10
- 출처: 논문 §8.1 (p.9)
- 영역: eval, xai
- 출처 차이: SPEC-§8.3-07
> 정답 T-LIC, T-CFS, T-CSI를 동일 기준 척도와 perturbation에서 비교한다.

### PAPER-§8.1-11
- 출처: 논문 §8.1 (p.9)
- 영역: eval, xai
- 출처 차이: SPEC-§8.3-06
> 효과 분산이 작으면 상관 대신 절대 오차·null 위양성을 기록한다.

### PAPER-§8.1-12
- 출처: 논문 §8.1 (p.9)
- 영역: eval, xai
- 출처 차이: SPEC-§8.3-07, SPEC-§6.4-05 (명세는 복원 RMSE, 부호 정확도, lag peak 위치, top-k Jaccard로 표기)
> 고정 모델 paired bootstrap과 시드/구조 재탐색 refit의 변동을 분리하고, 공통 Q_eval에서 상위 항의 Jaccard, 선택 빈도, 부호 안정성, lag peak 오차를 보고한다.

### PAPER-§8.2-01
- 출처: 논문 §8.2 (p.9)
- 영역: train
- 출처 차이: SPEC-§2.1-08, SPEC-§7-07, SPEC-§8.2-12, SPEC-§9-02
> RTX 4070 Ti 12GB 환경에서 L=60/120/250, rank=4/8/16, lag basis=4/8/16, 초기 20~40 그룹, batch 32~128의 경량 후보부터 프로파일링한다.

### PAPER-§8.2-02
- 출처: 논문 §8.2 (p.9)
- 영역: train, serving, xai
- 출처 차이: SPEC-§5-14, SPEC-§9-04, SPEC-§9-06
> PyTorch 기반 fold cache, chunked atom 평가, GPU warm-up/sync를 포함한 peak VRAM, 훈련·탐색·추론·XAI 시간 측정을 분리한다.

### PAPER-§8.2-03
- 출처: 논문 §8.2 (p.9) — 앞 문장(구현·프로파일링 초기값)에 대한 문장("이는")
- 영역: train, general
- 출처 차이: —
> 이는 초기 제안값이며 측정된 리소스 사용량은 아니다.

### PAPER-§8.2-04
- 출처: 논문 §8.2 (p.9)
- 영역: serving
- 출처 차이: SPEC-§9-10, SPEC-§9-11 (명세는 데이터 지연과 GPU runtime 모니터링을 추가)
> 운영에서는 daily batch 추론과 기준 모델 fallback, model/reference version, stale/missing rate와 데이터 drift, 실현 레이블 도착 이후 horizon별 성능·calibration을 감시한다.

### PAPER-§8.2-05
- 출처: 논문 §8.2 (p.9)
- 영역: data, train, xai
- 출처 차이: SPEC-§9-05, SPEC-§9-09 (명세 수용 기준은 row/order 재현 및 fold cache 격리를 추가)
> 정확성 테스트는 point-in-time join, label purge, 기저 및 ledger 완전성, 미분-차분 일치, cache parity를 포함한다.

### PAPER-§8.3-01
- 출처: 논문 §8.3 (p.9)
- 영역: general
- 출처 차이: —
> 본 연구의 가장 큰 위험은 금융의 낮은 신호와 비정상성으로 인해 고차 함수가 예측력을 개선하지 못하거나, 예측력이 개선되어도 정답 상호작용이 복원되지 않는 것이다.

### PAPER-§8.3-02
- 출처: 논문 §8.3 (p.9)
- 영역: general, eval
- 출처 차이: SPEC-§7-03
> 다종목, 부분 풀링과 수축은 이를 완화하려는 방법이지 독립 표본 및 식별성을 보장하지 않는다.

### PAPER-§8.3-03
- 출처: 논문 §8.3 (p.9)
- 영역: xai, eval
- 출처 차이: —
> 실데이터의 개별 기여도 정답은 관측할 수 없으므로 합성 복원, 참조 의존성, 지원 영역, 시간 안정성을 함께 제시해야 한다.

### PAPER-§8.3-04
- 출처: 논문 §8.3 (p.9)
- 영역: general
- 출처 차이: SPEC-§10-03
> T-CHIN Full/Lite/Hybrid의 선택은 실증에 근거하며 현 단계에서는 신규성, SOTA, 수익성, 가속률의 우위를 주장하지 않는다.

### PAPER-§재현성-01
- 출처: 논문 연구 상태 및 재현성 상자 (p.10)
- 영역: general
- 출처 차이: SPEC-§0-01, SPEC-§10-03
> 본 논문은 구현 전 연구 설계를 다룬다.

### PAPER-§재현성-02
- 출처: 논문 연구 상태 및 재현성 상자 (p.10)
- 영역: general
- 출처 차이: —
> 원천 금융 데이터 확보, 베이스라인 재적합, 신규 T-CHIN 학습, 실측 latency/VRAM, 설명 정확도 시험은 시행하지 않았다.

### PAPER-§재현성-03
- 출처: 논문 연구 상태 및 재현성 상자 (p.10)
- 영역: general, eval
- 출처 차이: SPEC-§9-06
> 별도 개발 명세의 모듈 계약 및 실험 표에 따라 로그, config, seed, 코드·자료 버전, 평가 cutoff와 참조분포를 기록한다.

### PAPER-§재현성-04
- 출처: 논문 연구 상태 및 재현성 상자 (p.10)
- 영역: general
- 출처 차이: SPEC-§0-14
> 제안된 수치에서 목표값·예시·기존 자료 결과를 혼용하지 않는다.
