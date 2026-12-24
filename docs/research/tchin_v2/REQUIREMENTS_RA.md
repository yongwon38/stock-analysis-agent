# RA-TCHIN v2.1 요구사항 목록 (REQUIREMENTS_RA)

원문 두 파일의 모든 문장, 항목, 표의 행, 수식, 코드를 그대로 옮긴 목록이다. 의역하지 않는다.
이 목록과 원문이 다르면 원문이 우선한다. 논문의 이미지 수식은 명세의 같은 절에 LaTeX로 있다.

- `RA-SPEC`: `RA-TCHIN_v2.1_개발및실험명세.md`
- `RA-PAPER`: `RA-TCHIN_v2.1_논문초안.pdf` (추출본 `RA-TCHIN_v2.1_논문초안.txt`)
- 상태: 전제(설명·인용), 구현(코드와 테스트가 있음), 코드만(코드는 있으나 실제 자료로 실행·측정하지 않음),
  조건부(원문이 정한 조건을 만족할 때만 실행), 대기,
  사용자 제외·변경·자료 없음(`DEVIATIONS.md`에 기록).
- 구현은 실행을 뜻하지 않는다. 실제 자료로 실행한 단계는 D0, R0, R1-희소다. 결과는 `docs/research/s0/ra_tchin_results.md`에 있다.

## RA-SPEC

### RA-SPEC-§0-01
> **Residual Axial Temporal CHIN (Teacher-Free)**  
상태: 전제 | 위치: 계획 전체

### RA-SPEC-§0-02
> 2026년 12월 24일 | 연구 설계안 | T-CHIN v2 후속 후보
상태: 전제 | 위치: 계획 전체

### RA-SPEC-§0-03
> > 목표: 단순 과거평균을 안정적으로 상회하는 금융 시계열 조건부 평균 예측기를 개발한다. 성능을 최우선으로 하고 해석력과 비용은 성능이 검증된 후보 사이에서 최적화한다. 지식 증류, LightGBM 교사, 교사의 예측값·중간표현·잔차를 학습 목표로 사용하는 절차는 전부 제외한다. 신규 실험 결과는 아직 없다.
상태: 전제 | 위치: 계획 전체

### RA-SPEC-§1-01
> 기존 T-CHIN 예측 성능 원인 분석 보고서 기준: 33개 변수 그룹, 실제 62개 피처 + 161개 mask/age 파생 피처(총 223개), 기본 120 거래일 이력, 17개 250일 OOS window(2007-10-05~2024-12-18). 2024-12-19 이후는 잠금 테스트로 유지한다.
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-02
> | 시계(거래일) | 1 | 5 | 20 | 60 | 120 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-03
> | P3 OOS R² vs historical mean | -0.017 | -0.013 | -0.094 | -0.105 | -0.086 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-04
> | Hybrid OOS R² vs historical mean | -0.018 | -0.020 | -0.048 | -0.126 | -0.140 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-05
> | P3 NLL - GARCH NLL | 0.038 | 0.058 | 0.156 | 0.442 | 0.316 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-06
> | Hybrid NLL - GARCH NLL | 0.009 | 0.014 | 0.024 | 0.033 | 0.034 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-07
> - GARCH 기반 분산 결합은 NLL 격차를 낮췄으나 조건부 평균의 성능을 복구하지 못했다. 평균과 분산 실패를 분리해야 한다.
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-08
> - 5일 예측 상관 약 0.055 및 과대한 예측 진폭(약 3배)이 보고되었다. 1일 상관 약 0.006. Shrinkage는 진폭을 낮추지만 상관 자체를 창조하지 않는다.
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-09
> - P3는 튜닝에서 64/85회 우세했으나 12/64회만 OOS에서 우위를 유지했다. P1 68/17, P2 71/12, Hybrid 73/28(우세/유지). 선택 과적합을 의심할 근거이며, 85개 비교는 중첩 의존성을 갖는다.
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-10
> - 기존 P3 약 17만, P1 약 8만 파라미터(단일 시계). 기존 fold 학습 표본 1,659~5,659(최신 최종 fold 5,909). 120일 horizon의 비중첩 블록은 단순 계산상 약 13~47개이며 엄밀한 유효표본수는 아니다.
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-11
> - 합성검증 1/3/10% 신호에서 P3 회수율 -23/-3/2%, P1 all -18/0/19%, small P1 5/24/38%, oracle 94/98/99%. 2개 window, 4개 seed의 1일 실험으로, 표적 종목 중심의 최근 5일 신호에 한정된다.
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-12
> - 120일 ARIMAX 9.8%, P2 8.2%는 탐색적 관찰. 2008~2009 제외 후 P3 20/60/120일 R² -0.021/-0.015/0.002이나 위기 삭제를 정식 평가로 취급하지 않는다.
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-13
> | 원인 가설 | 분리 검증 | 대응 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-14
> | 조건부 평균 진폭 과대 | OOF correlation·slope·MSE | baseline + 축소 잔차 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-15
> | 복잡도 대비 유효 표본 부족 | null, 1/3/10% planted signal | 저차·저랭크부터 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-16
> | lag basis의 표현 부족 | exact 5d projection | 원형 통계 shortcut |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-17
> | 평균·분산 목적 충돌 | MSE vs fixed scale NLL vs joint NLL | 평균 학습 독립 |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-18
> | 시간·변수 동적 관계 부족 | Time-only/Variable-only/Axial | 축분리 attention |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§1-19
> | tuning 과적합 | nested walk-forward | 탐색 축소, locked test |
상태: 전제 | 위치: 기존 결과 재인용. 새 결과가 아님

### RA-SPEC-§2-01
> RA-TCHIN은 기존 CHIN의 명시적 signed interaction에 예측 수준 residual shrinkage, 내부 Pre-LN residual, 시간/변수 attention, 선택적 가중치 공유 반복 블록을 결합한다.
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-02
> 모든 학습은 관측된 실제 실현 수익률을 기준으로 한다.
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-03
> | 구성 | 기본 정책 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-04
> | Historical mean residual | 사용; zero correction 허용 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-05
> | Linear skip + CHIN | 사용; 각각의 기여 검증 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-06
> | Pre-LN residual | 사용 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-07
> | Time/Variable axial attention | 실험 후 선택 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-08
> | Loop (shared block) | K=1 기본, K=2/3 후보 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-09
> | Signed pair | 보존, 저랭크·희소 |
상태: 변경 | 위치: chin.py는 저랭크. R1-희소는 쌍마다 전체 계수. DEVIATIONS

### RA-SPEC-§2-10
> | 3차 이상 | 초기 제외, pair 성능 확보 이후만 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-11
> | Teacher, KD, LGBM loss | 완전 제외 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-12
> | GARCH | 독립 benchmark 및 선택적 scale, 교사 아님 |
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-13
> Residual 연결은 학습 최적화 수단, residual shrinkage는 통계적 위험 제어 수단이다.
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§2-14
> Loop parameter sharing은 파라미터 감소 수단이나 연산량 및 활성 메모리를 자동으로 감소시키지 않는다.
상태: 구현 | 위치: run.py VARIANTS, chin.py

### RA-SPEC-§3-01
> 거래일 t의 실제 예측 cutoff(예: 한국장 종가 직후)를 고정한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-02
> 미국 해당 날짜 종가가 아직 확정되지 않았다면
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-03
> 이전 미국 거래일 확정값만 사용한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-04
> 공표 timestamp 및 vintage를 경제지표에 적용하고 기업행사는 당시 알려진 정보만 사용한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-05
> $$
> X_t\in\mathbb R^{L\times F},\quad M_t\in\{0,1\}^{L\times F},\quad A_t\in\mathbb R_+^{L\times F},
> \quad y_{t,h}=\log(P_{t+h}/P_t),\quad h\in\{1,5,20,60,120\}.
> $$
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-06
> P는 사전 정의한 기업행사 정합 가격.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-07
> 수정주가 총수익률과 실제 종가 예측을 혼합하지 않는다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-08
> 추세는 60/120 거래일 누적 로그수익률 또는 사전 정의한 threshold 기반 상승/중립/하락.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-09
> 로그수익률 중앙값을 추정할 때 가격 중앙값은 $P_t\exp(\hat y)$; 로그수익률 평균의 exp 변환이 기대 가격이라는 보장은 없다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-10
> - target 가격/거래량/변동성, SK하이닉스·NVDA 등 관련 주가, SOXX/SOXL 등 ETF, 환율·금리·VIX·공포탐욕, 유가·금, 시장 지수 등. SOXL의 일일 레버리지 리밸런싱을 유의한다.
상태: 변경 | 위치: 공포탐욕지수는 자료 없음, 기본 입력은 22그룹. DEVIATIONS

### RA-SPEC-§3-11
> - 원시 레벨보다 log-return, volatility, spread, volume z-score 중심. 음수 가격 가능 원자재는 정의 가능한 변화량 사용. 최근 1/5/20일 수익률, 5/20일 volatility, 업종/시장 수익률을 exact shortcut으로 보존.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-12
> - 휴장·미공표를 zero return으로 처리하지 않는다. forward-fill age와 mask 기록. scaling, winsorization, basis fit, imputation은 fold의 훈련 정보에만 fit.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§3-13
> - horizon별 label_end=t+h. 과거 origin이라도 label maturity 이전이면 train/tune/calibration에 사용 금지.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-SPEC-§4-01
> $$
> m_{t,h}=\frac{1}{|\mathcal I_{t,h}|}\sum_{s\in\mathcal I_{t,h}}y_{s,h},
> \qquad \mathcal I_{t,h}=\{s:s+h\le t,\ s\in\text{allowed history}\}.
> $$
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-02
> 기존 historical mean 정의를 재현하고 expanding/rolling variant는 별도 비교한다.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-03
> 학습 target의 baseline도 당시 관측 가능 정보만 이용한다.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-04
> $$
> \hat\mu_{t,h}=m_{t,h}+\lambda_{L,h}\ell_{t,h}+\lambda_{C,h}f_{\theta,h}(X_t,M_t,A_t),
> \quad \ell_{t,h}=\beta_h^\top z_t.
> $$
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-05
> z는 fold 내부 표준화한 exact lag 및 통계 피처.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-06
> Ridge/Elastic Net을 통해 linear skip의 자유도를 통제한다.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-07
> CHIN은 비선형 효과를 후보로 학습한다.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-08
> joint training에서는 두 경로의 중복과 기여도 비식별성이 있을 수 있다.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-09
> 보조 실험에서 linear fit 고정 후 actual residual을 학습하되 expanding cross-fit residual을 활용한다.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4-10
> 자체 모델의 실제 예측오차 보정이지 교사 예측 모사가 아니다.
상태: 구현 | 위치: features.anchor, linear.py, chin.RATchin

### RA-SPEC-§4.1-01
> 단일 correction d, baseline 오차 e=y-m에 대해 과거 OOF calibration 표본에서:
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-02
> $$
> \lambda_h^\star=\arg\min_{0\le\lambda\le1}\sum_i(e_{i,h}-\lambda d_{i,h})^2+\eta_h\lambda^2
> =\operatorname{clip}_{[0,1]}\frac{\sum_i e_{i,h}d_{i,h}}{\sum_i d_{i,h}^2+\eta_h}.
> $$
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-03
> 두 branch는 joint constrained ridge 또는 사전 명시한 staged residual로 보정한다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-04
> 같은 e에 각각 fit 후 합산하면 중복 신호 과대평가 위험이 있다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-05
> $$
> R(\lambda)-R(0)=\lambda^2\mathbb E[d^2]-2\lambda\mathbb E[ed].
> $$
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-06
> lambda=0은 기준선 복귀.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-07
> 양의 correlation과 과도한 amplitude가 공존할 수 있다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-08
> population risk 개선 가능성이 유한 검증 표본에서 미래 성능을 보장하지 않는다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§4.1-09
> horizon별 보정부터 시작하며 regime별 계수는 충분한 표본에서 partial pooling으로 검토. raw/corrected R², gate 및 shrink factor 모두 기록.
상태: 구현 | 위치: run.calibrate, evaluate.py, ledger.py. 국면별 계수는 표본이 충분할 때의 선택 사항이라 쓰지 않음

### RA-SPEC-§4.1-10
> 미래 test 값을 사용한 재보정 금지.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-SPEC-§5.1-01
> $X\in\mathbb R^{B\times L\times F}$에서 변수별 그룹 j=1…p(p=33), 시간 patch q=1…T를 구성한다.
상태: 변경 | 위치: features.TOKENS(33그룹). 기본 입력은 22그룹. DEVIATIONS

### RA-SPEC-§5.1-02
> L=120, daily T=120 및 5일 non-overlap T=24 비교.
상태: 변경 | 위치: features.TOKENS. 비교 시험에서 L=60, 20. DEVIATIONS

### RA-SPEC-§5.1-03
> 최근 5일 exact shortcut 보존; 추가 후보는 recent-daily + older patch. patch 안의 순서·relative age를 보존한다.
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-SPEC-§5.1-04
> $$
> H^0_{b,q,j}=\phi_j(X_{b,\mathcal P_q,j},M_{b,\mathcal P_q,j},A_{b,\mathcal P_q,j})+e_j+e_q,\quad H^0\in\mathbb R^{B\times T\times p\times d}.
> $$
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-SPEC-§5.1-05
> 공유 projection + group embedding 기본, 그룹별 피처 차원은 padding/mask. patch가 전부 unavailable이면 invalid query/key 처리. all-invalid sequence는 안전한 dummy key를 열고 결과 0. forward-filled 정보는 age 반영.
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-SPEC-§5.1-06
> B축은 절대 섞지 않는다.
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-SPEC-§5.2-01
> $$
> U=H+\alpha_T\operatorname{MHA}_T(\operatorname{LN}(H);M),\quad
> V=U+\alpha_V\operatorname{MHA}_V(\operatorname{LN}(U);M),
> $$
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-02
> $$
> F_\theta(H)=V+\alpha_F\operatorname{FFN}(\operatorname{LN}(V)).
> $$
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-03
> Time: [B*p,T,d], mask [B*p,T].
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-04
> Variable: [B*T,p,d], mask [B*T,p].
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-05
> 각 residual 후 invalid token zero. alpha 초기 0.1~0.5 또는 1 대조군; 0이면 초기 branch gradient가 차단될 수 있다.
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-06
> 최종 origin forecast만 하면 관측 window 내부 bidirectional attention 허용. timestep별 auxiliary label/prefix output은 causal mask 별도.
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-07
> 시간축에서 NVDA 과거 흐름을 요약한 후 변수축에서 하이닉스·환율·SOXL 등의 시변 관계를 학습하며 후속 블록을 통해 재정제한다.
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-08
> 인과관계 증명은 아니다.
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-09
> EXAONE Tabular CAST의 sample/feature 축 교대 개념을 참고하되 sample 간 ICL, pretrained model은 가져오지 않는다.
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-10
> 여기서는 동일 origin의 시간 patch가 행이다.
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.2-11
> Crossformer의 cross-time/cross-dimension 구조와 직접 관련되며 단순 결합만으로 신규성을 주장하지 않는다.
상태: 구현 | 위치: axial.AxialBlock

### RA-SPEC-§5.3-01
> Dense joint score $O(T^2p^2d)$, axial score $O((pT^2+Tp^2)d)$; projection/FFN 별도 $O(Tpd^2)$.
상태: 코드만 | 위치: cost.sdpa_profile. 측정하지 않음

### RA-SPEC-§5.3-02
> | p | T | joint score/head | axial | 이론비 |
상태: 코드만 | 위치: cost.sdpa_profile. 측정하지 않음

### RA-SPEC-§5.3-03
> | 33 | 120 | 15,681,600 | 605,880 | 25.88x |
상태: 코드만 | 위치: cost.sdpa_profile. 측정하지 않음

### RA-SPEC-§5.3-04
> | 33 | 24 | 627,264 | 45,144 | 13.89x |
상태: 코드만 | 위치: cost.sdpa_profile. 측정하지 않음

### RA-SPEC-§5.3-05
> 이는 score element 수 비이며 실제 GPU 속도비가 아니다.
상태: 코드만 | 위치: cost.sdpa_profile. 측정하지 않음

### RA-SPEC-§5.3-06
> SDPA kernel, mask, projection, CHIN 비용을 실측한다.
상태: 코드만 | 위치: cost.sdpa_profile. 측정하지 않음

### RA-SPEC-§6-01
> $$
> H^{k+1}=(1-\gamma)F_\theta(H^k)+\gamma H^0,\quad k=0,\ldots,K-1.
> $$
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§6-02
> K=1 기본, K=2/3 비교. gamma=0 기본, 0.1/0.2 anchor는 선택적 heuristic.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§6-03
> 같은 블록 공유로 반복 정제 효과를 검증한다.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§6-04
> 동일 depth의 untied block 대조로 capacity와 sharing 효과 분리.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§6-05
> 파라미터는 공유되나 forward 연산 및 activation 저장량은 대체로 K에 비례하며 checkpointing은 연산 추가.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§6-06
> 추론 K를 임의
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§6-07
> 변경하거나 adaptive halting은 제외.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§6-08
> Looped Transformer의 ICL 이론은 금융 예측 증거가 아니다.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-SPEC-§7-01
> 고정 lag basis $B\in\mathbb R^{L\times R}$와 관측 mask로 각 그룹 j의 scalar return channel을 압축한다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-SPEC-§7-02
> 다채널 확장은 group/channel basis로 정의하되 최초에는 대표 return과 원형 통계를 사용한다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-SPEC-§7-03
> $$
> u_{t,j,r}=\frac{\sum_{\ell=0}^{L-1}B_{\ell r}m_{t-\ell,j}x_{t-\ell,j}}{\epsilon+\sum_{\ell=0}^{L-1}|B_{\ell r}|m_{t-\ell,j}}.
> $$
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-SPEC-§7-04
> 최근 1/5/20일 basis 및 exact shortcut 포함.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-SPEC-§7-05
> normalization에 따른 sum/mean scale 차이를 보정. basis에서 recent 5d return projection 오차를 train 및 holdout으로 검증.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-SPEC-§7-06
> $$
> f_{\theta,h}=b_h+\sum_j a_{j,h}(u_j)+\sum_{(j,k)\in\mathcal E}
> g_{jk,h}(c_t)\sum_{r=1}^{R_q}w_{jk,h,r}(v_{j,r}^\top u_j)(v_{k,r}^\top u_k).
> $$
상태: 변경 | 위치: chin.py는 원문 식. R1-희소는 저랭크와 gate 없이 전체 계수. DEVIATIONS

### RA-SPEC-§7-07
> - R=4/8, pair rank R_q=2/4 초기. p=33의 528개 pair 중 10~30개 후보. 도메인 기반 고정 후보 및 train OOF residual 기반 screening. screening 없는 대조군도 비교.
상태: 변경 | 위치: linear.screen_pairs, configs/ra_tchin.yaml(33그룹). 기본 입력은 22그룹. DEVIATIONS

### RA-SPEC-§7-08
> - $g_{jk,h}(c)=\tanh(\omega^\top_{jk,h}c+b_{jk,h})$는 signed contextual gate. c는 axial masked pooled representation 및 시장 국면 요약. pair sign은 gate 단독이 아니라 전체 $I_{jk}$에서 판단. gate와 w product의 scale/sign 비식별성 존재.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-SPEC-§7-09
> - 3차 이상 초기 배제. pair 개선 및 synthetic 고차 회수 이후에만 추가.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-SPEC-§7.1-01
> $$
> \hat\mu=m+\lambda_L\ell+\lambda_C b+\lambda_C\sum_j a_j+\lambda_C\sum_{j,k}I_{jk}.
> $$
상태: 구현 | 위치: ledger.py

### RA-SPEC-§7.1-02
> 각 예측별 main/pair/horizon/lag ledger를 기록하고 합산 검증한다.
상태: 코드만 | 위치: ledger.py, 테스트. R1-희소의 ledger는 저장하지 않음

### RA-SPEC-§7.1-03
> context c가 전 변수에 의존하면 implicit 고차 항이 존재하므로 **contextual additive ledger**이지 순수 functional ANOVA나 인과 기여가 아니다.
상태: 구현 | 위치: ledger.py

### RA-SPEC-§7.1-04
> static gate/시장 context 제한/contextual gate 비교.
상태: 구현 | 위치: ledger.py

### RA-SPEC-§7.1-05
> 필요하면 train reference distribution에서 lower-order projection 제거를 검토하나 상관된 변수에서는 분해 정의에 의존한다.
상태: 구현 | 위치: ledger.py

### RA-SPEC-§7.1-06
> masking/perturbation 후 전체 forward sensitivity 측정. attention map은 진단용이지 SHAP 대체를 보장하지 않는다.
상태: 구현 | 위치: ledger.py

### RA-SPEC-§8.1-01
> 시계별 train robust scale $s_h$, 사전 고정 weight $w_h$, matured-label mask $m^y$.
상태: 구현 | 위치: training.fit

### RA-SPEC-§8.1-02
> $$
> \min_{\beta,\theta}\frac{\sum_{i,h}w_h m^y_{i,h}[(y_{i,h}-m_{i,h}-\ell_{i,h}-f_{\theta,h})/s_h]^2}{\sum_{i,h}w_h m^y_{i,h}}
> +\rho_2\|\theta\|_2^2+\rho_L\|\beta\|_2^2+\rho_E\sum_{(j,k)}\|w_{jk}\|_2.
> $$
상태: 변경 | 위치: training.fit(rho_M 추가), warmstart.py(R1-희소). DEVIATIONS

### RA-SPEC-§8.1-03
> MSE를 primary로 하고 Huber는 robust 대조군(조건부 평균과 반드시 일치하지 않음). calibration lambda는 past OOF에서 별도 추정. joint vs staged linear+actual residual 실험 구분.
상태: 구현 | 위치: training.fit

### RA-SPEC-§8.1-04
> 정규화는 ridge prior 및 group sparsity 해석과 연결되지만 causal 보장은 없다.
상태: 구현 | 위치: training.fit

### RA-SPEC-§8.2-01
> $$
> y_{t,h}\mid X_t\sim t_{\nu_h}(\hat\mu_{t,h},\sigma_{t,h}),\quad \nu_h>2,\quad\sigma_{t,h}>0.
> $$
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-SPEC-§8.2-02
> t-scale sigma와 표준편차 $\sigma\sqrt{\nu/(\nu-2)}$ 구분.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-SPEC-§8.2-03
> GARCH 표준편차는 t-scale로 변환, horizon aggregation은 conditional covariance 가정에 맞추거나 horizon별 별도 적합. sqrt(h)는 일반 법칙 아님.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-SPEC-§8.2-04
> - Pure: mean head freeze 후 scale head(softplus+floor) 실현 수익률로 학습. GARCH 없음.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-SPEC-§8.2-05
> - Optional GARCH-scale: 실제 return으로 독립 적합한 scale을 결합; 교사 loss·pseudo-label·증류 없음.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-SPEC-§8.2-06
> - Joint Student-t NLL은 scale weighting이 mean을 왜곡할 수 있어 독립 평균 MSE 대비 검증. Mean 악화 시 reject.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-SPEC-§8.2-07
> - NLL/CRPS/coverage/PIT/VaR breach는 확률 검증이며 R² 대체가 아님.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-SPEC-§9-01
> PyTorch 핵심 axial block 예시(문서 제작 환경에서는 PyTorch 실행 검증하지 않음).
상태: 구현 | 위치: axial.py, shrinkage.py, test_ra_model.py

### RA-SPEC-§9-02
> Data ingestion, group tokenizer, CHIN head, split pipeline는 별도 구현한다.
상태: 구현 | 위치: axial.py, shrinkage.py, test_ra_model.py

### RA-SPEC-§9-03
> ~~~python
> from __future__ import annotations
> import torch
> from torch import Tensor, nn
>
> class AxialBlock(nn.Module):
>     """Pre-LN temporal/variable attention within one origin window."""
>     def __init__(self, d: int = 32, heads: int = 2,
>                  dropout: float = 0.1, expansion: int = 2) -> None:
>         super().__init__()
>         self.nt, self.nv, self.nf = (nn.LayerNorm(d) for _ in range(3))
>         self.at = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
>         self.av = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
>         self.ff = nn.Sequential(nn.Linear(d, d * expansion), nn.GELU(),
>                                 nn.Dropout(dropout), nn.Linear(d * expansion, d))
>         self.scale = nn.Parameter(torch.full((3,), 0.2))
>
>     @staticmethod
>     def _attn(layer: nn.MultiheadAttention, x: Tensor, valid: Tensor) -> Tensor:
>         """All-invalid rows: open a dummy key, then zero invalid query outputs."""
>         padding = (~valid).clone()
>         padding[:, 0] = padding[:, 0] & valid.any(dim=1)
>         x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
>         out, _ = layer(x, x, x, key_padding_mask=padding, need_weights=False)
>         return out.masked_fill(~valid.unsqueeze(-1), 0.0)
>
>     def forward(self, x: Tensor, valid: Tensor) -> Tensor:
>         """x: [B,T,P,D]; valid: [B,T,P] boolean."""
>         b, t, p, d = x.shape
>         mask = valid.unsqueeze(-1)
>         x = x.masked_fill(~mask, 0.0)
>         z = self.nt(x).transpose(1, 2).reshape(b * p, t, d)
>         m = valid.transpose(1, 2).reshape(b * p, t)
>         z = self._attn(self.at, z, m).reshape(b, p, t, d).transpose(1, 2)
>         x = (x + self.scale[0] * z).masked_fill(~mask, 0.0)
>         z = self.nv(x).reshape(b * t, p, d)
>         z = self._attn(self.av, z, valid.reshape(b * t, p)).reshape(b, t, p, d)
>         x = (x + self.scale[1] * z).masked_fill(~mask, 0.0)
>         return (x + self.scale[2] * self.ff(self.nf(x))).masked_fill(~mask, 0.0)
>
> class SharedAxialEncoder(nn.Module):
>     """Weight-tied iterations; no cross-batch attention."""
>     def __init__(self, block: AxialBlock, steps: int = 1, anchor: float = 0.0) -> None:
>         super().__init__()
>         if steps < 1 or not 0.0 <= anchor < 1.0:
>             raise ValueError("Invalid steps/anchor")
>         self.block, self.steps, self.anchor = block, steps, anchor
>
>     def forward(self, x: Tensor, valid: Tensor) -> Tensor:
>         h0 = x.masked_fill(~valid.unsqueeze(-1), 0.0)
>         h = h0
>         for _ in range(self.steps):  # sequential dependence: O(K)
>             h = (1 - self.anchor) * self.block(h, valid) + self.anchor * h0
>         return h
> ~~~
상태: 구현 | 위치: axial.py, shrinkage.py, test_ra_model.py

### RA-SPEC-§9-04
> Unit tests: shape, dtype, B permutation equivariance, invalid token perturbation invariance, all-missing finite forward/backward, K=1 동일성, weight sharing parameter ID, cutoff 이후 정보 변조 불변성, mask semantics.
상태: 구현 | 위치: axial.py, shrinkage.py, test_ra_model.py

### RA-SPEC-§9-05
> SDPA kernel profile.
상태: 구현 | 위치: axial.py, shrinkage.py, test_ra_model.py

### RA-SPEC-§9-06
> ~~~python
> import numpy as np
> from numpy.typing import NDArray
>
> def fit_shrinkage(error: NDArray[np.float64], correction: NDArray[np.float64],
>                   eta: float = 0.0) -> float:
>     """Scalar calibration on point-in-time OOF predictions only."""
>     if error.shape != correction.shape or eta < 0:
>         raise ValueError("shape mismatch or negative eta")
>     finite = np.isfinite(error) & np.isfinite(correction)
>     e, d = error[finite], correction[finite]
>     denominator = float(d @ d) + eta
>     return float(np.clip((e @ d) / denominator, 0.0, 1.0)) if denominator > 0 else 0.0
> ~~~
상태: 구현 | 위치: axial.py, shrinkage.py, test_ra_model.py

### RA-SPEC-§10-01
> | ID | 모형 / 실험 | 비교 목적 |
상태: 구현 | 위치: run.py, evaluate.py

### RA-SPEC-§10-02
> | B0 | Historical mean, zero return | 필수 기준선 |
상태: 구현 | 위치: run.py, evaluate.py

### RA-SPEC-§10-03
> | B1 | Ridge/Elastic Net exact lag, ARIMAX | 선형·시차 신호 |
상태: 사용자 제외 | 위치: 기존 결과 사용(ElasticNet, ARIMAX). DEVIATIONS

### RA-SPEC-§10-04
> | B2 | GARCH distribution / MLP / DLinear | 비교, LGBM 독립 선택 |
상태: 사용자 제외 | 위치: 기존 GARCH-t. MLP, DLinear 결과 없음. DEVIATIONS

### RA-SPEC-§10-05
> | D0 | 기존 T-CHIN OOF correction + shrink | 재학습 없는 진폭 진단 |
상태: 구현 | 위치: run.py, evaluate.py

### RA-SPEC-§10-06
> | R0 | baseline + linear skip, shrink | 약신호 최소 구조 |
상태: 구현 | 위치: run.py, evaluate.py

### RA-SPEC-§10-07
> | R1 | R0 + small CHIN main/pair, no attention | 비선형 가치 |
상태: 코드만 | 위치: run.py VARIANTS R1. 실제 자료 실행은 R1-희소로 대신함. DEVIATIONS

### RA-SPEC-§10-08
> | R2-T | R1 + Time-only | temporal 표현 |
상태: 코드만 | 위치: run.py VARIANTS. R1이 기준을 넘지 못해 보류

### RA-SPEC-§10-09
> | R2-V | R1 + Variable-only | 변수 관계 |
상태: 코드만 | 위치: run.py VARIANTS. R1이 기준을 넘지 못해 보류

### RA-SPEC-§10-10
> | R2-A | R1 + Axial K=1 | 양축 추가 가치 |
상태: 코드만 | 위치: run.py VARIANTS. R1이 기준을 넘지 못해 보류

### RA-SPEC-§10-11
> | R3-Tied | R2-A K=2/3 shared | 반복 정제 |
상태: 조건부 | 위치: R2-A가 R1보다 나을 때 실행

### RA-SPEC-§10-12
> | R3-Untied | R2-A depth=2/3 untied | 동일 depth 비교 |
상태: 조건부 | 위치: R2-A가 R1보다 나을 때 실행

### RA-SPEC-§10-13
> | R4 | optional triple / probabilistic head | 선행 통과 이후만 |
상태: 조건부 | 위치: 앞 단계가 채택 기준을 통과한 뒤에만 실행

### RA-SPEC-§10-14
> 경량 PatchTST, iTransformer, Crossformer 중 동일 자원에서 가능한 benchmark 선별.
상태: 사용자 제외 | 위치: 기존 iTransformer 등 사용. PatchTST, Crossformer 결과 없음. DEVIATIONS

### RA-SPEC-§10-15
> 모든 모델 동일 cutoff/horizon/target/scoring과 tuning budget.
상태: 변경 | 위치: 탐색 횟수가 모형마다 다르다. DEVIATIONS

### RA-SPEC-§10-16
> Single-horizon 먼저, multi-horizon 공유는 별도 실험 (negative transfer 체크).
상태: 구현 | 위치: run.py, evaluate.py

### RA-SPEC-§10.1-01
> 기존 17 dev fold, history mean 정의/score alignment/market timestamp/scaler train range/label maturity 재현.
상태: 구현 | 위치: diagnose.basis_check, run.shrink_saved

### RA-SPEC-§10.1-02
> D0 OOF residual, calibration slope, correlation, amplitude 확인.
상태: 구현 | 위치: diagnose.basis_check, run.shrink_saved

### RA-SPEC-§10.1-03
> 각 origin의 train/tune/calibration 모두 past-only여야 함.
상태: 구현 | 위치: diagnose.basis_check, run.shrink_saved

### RA-SPEC-§10.1-04
> Exact recent 5d basis의 train projection 및 holdout projection R²/amplitude를 검증하여 표현력 실패와 최적화 실패를 분리.
상태: 구현 | 위치: diagnose.basis_check, run.shrink_saved

### RA-SPEC-§10.2-01
> 실제 X의 correlation/missingness 유지, 독립 noise로 nominal SNR 설정:
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-02
> $$
> Y^{syn}=\sqrt{\rho}S(X)+\sqrt{1-\rho}\epsilon,\quad
> \mathbb E[S]=0,\ \operatorname{Var}(S)=1,\ \epsilon\sim N(0,1).
> $$
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-03
> rho=0/0.01/0.03/0.10. ① null ② recent 5d target linear ③ NVDA lag × FX cross-variable ④ regime-dependent sign reversal ⑤ nonlinear lag 조합 ⑥ optional triple/XOR.
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-04
> 모든 효과는 causal availability에 맞춰 생성.
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-05
> Oracle은 알려진 합성 S로 평가하는 비교 기준일 뿐 교사 아님.
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-06
> Seed 최소 8개 권장, 복수 fold/regime의 median 및 변동성.
상태: 사용자 제외 | 위치: 시드 1개, 잡음 1벌. 여러 fold와 국면은 유지. DEVIATIONS

### RA-SPEC-§10.2-07
> 실제 성과와 합성 성과 구분.
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-08
> 초기 heuristic: 3% 신호 회수율 50% 이상(회수율 분모 oracle 또는 이론 R² 정의를 고정), null에서 raw correction 음의
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-09
> R² 여부와 calibrated baseline 복귀를 검토.
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-10
> 통계적 보증이 아니다.
상태: 구현 | 위치: synthetic.py

### RA-SPEC-§10.2-11
> 실패 시 basis·loss·regularization 확인, 구조 확대 보류.
상태: 변경 | 위치: 기준 미달 뒤 실제 자료 실행. 구조 확대(R2 이후)는 보류. DEVIATIONS

### RA-SPEC-§10.3-01
> Nested chronological walk-forward.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-02
> Outer origin t에서 training label_end≤cutoff. inner train/validation/calibration boundary마다 미성숙 label purge.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-03
> Lookback의 과거 겹침 자체와 label overlap을 구분, strict nonoverlap sensitivity.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-04
> 각 outer test 이전 hyperparameter/feature/threshold/calibration 고정. daily vs periodic refresh 사전 정의.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-05
> Train → inner validation (selection/early stopping) → 별도 past OOF calibration → next-fold prediction.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-06
> 필요시
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-07
> inner rolling crossfit으로 selection/calibration 분리.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-08
> 기존 17-window dev는 모델 설계에 사용됐으므로 완전 미관측 아님.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-09
> $$
> R^2_{\mathrm{OOS},h}=1-\frac{\sum_t(y_{t,h}-\hat\mu_{t,h})^2}{\sum_t(y_{t,h}-m_{t,h})^2}.
> $$
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-10
> - Primary: horizon별 pooled OOS R², MSE ratio; 사전 aggregate 필요시 horizon별 MSE ratio 동일 가중. Historical mean/R0 대비 추가 개선.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-11
> - Diagnostic: raw/calibrated correlation, bias, slope/intercept(평가용), std ratio, sign accuracy 및 baseline, fold별 tail/worst crisis loss.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-12
> - Inference: 타깃 overlap 반영한 HAC/DM 또는 paired moving-block bootstrap loss differential, block length h 이상 출발점 및 sensitivity. long horizon uncertainty 명시. Nested forecast DM 한계, Clark-West 보조(해당 가정에서). 복수 모델/시계 비교는 사전 primary와 Holm 보정 또는 exploratory 표기.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-13
> - 위기 포함 전체 primary; 위기 제외는 robustness. 기존 17 fold를 독립 표본처럼 다루지 않는다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-14
> 채택: raw와 calibrated 모두 확인, baseline 대비 positive OOS R² 및 이전 단계 대비 loss 감소·window 개선 방향·비용을 검증.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-15
> 수치 threshold는 dev 전 사전 지정.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-16
> 유의성 부족이면 확정 개선 주장 금지.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-17
> 개선 후보가 없으면 historical mean/R0 유지.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-SPEC-§10.3-18
> Locked test(2024-12-19 이후)는 frozen model evaluation으로 한 번만 수행; 확보 데이터와 horizon maturity 확인.
상태: 대기 | 위치: 최종 후보에 한 번만. 사용자 승인 필요

### RA-SPEC-§11-01
> | 항목 | 초기 탐색값 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-02
> | L, T | 120, 24/120 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-03
> | d/head | 16/32, 1/2 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-04
> | K | 1, 이후 2/3 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-05
> | FFN expansion | 1/2 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-06
> | lag basis/pair rank | 4/8, 2/4 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-07
> | pair budget | 10/20/30 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-08
> | dropout | 0.05~0.15 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-09
> | AdamW lr | 3e-4~1e-3, grad clip |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-10
> | batch | 16/32/64 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-11
> | tuning | 후보별 10~20 trial 이하 시작 |
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-12
> RTX 4070 Ti 12GB 목표.
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-13
> 값은 탐색 출발점이지 실측 아님. max memory, parameter count, training wall-clock, inference p50/p95/p99(batch1 및 batch>1, GPU warm-up/sync), CPU preprocessing, daily refresh 부하, 실패율 측정. torch.compile/SDPA, bf16/fp16은 안정성 확인 후 사용. loop 연산 증가 대비 이득이 없으면 제외.
상태: 코드만 | 위치: cost.py. 측정하지 않음

### RA-SPEC-§11-14
> 모듈: data(point-in-time parquet, 거래 calendar, immutable snapshot), features(train scaler/basis/group/shortcut), models(baseline/linear/CHIN/axial/tied/scale), training(purged split/tuning/crossfit/shrink, teacher 삭제), evaluation(synthetic oracle/OOS/XAI/cost/locked guard), serving(as-of ingestion/fallback/artifact registry/drift).
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-SPEC-§11-15
> Python 3.11, PyTorch CUDA(실제 driver 확인), numpy/pandas/pyarrow, sklearn/scipy, statsmodels/arch, optuna 선택, lockfile.
상태: 변경 | 위치: Python 3.12. 모듈 구성은 src/tchin/ra. DEVIATIONS

### RA-SPEC-§12-01
> - [ ] 기존 baseline 및 날짜/label maturity 누수 테스트
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-02
> - [ ] teacher/pseudo-label/KD loss 없음
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-03
> - [ ] actual target objective 및 past-only OOF calibration
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-04
> - [ ] null/linear/cross-lag/regime synthetic, basis projection
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-05
> - [ ] R0/R1/R2-T/V/A/K=1/2/3 tied/untied ablation (후속 조건부)
상태: 코드만 | 위치: R0와 R1-희소만 실행. 나머지는 결과 문서의 미실행 표

### RA-SPEC-§12-06
> - [ ] raw/calibrated prediction, lambda/ledger 저장
상태: 코드만 | 위치: 예측과 lambda는 저장. ledger는 ledger.py와 테스트만 있고 저장하지 않음

### RA-SPEC-§12-07
> - [ ] 시계별 pooled OOS R², uncertainty, crisis 포함, latency/peak memory
상태: 코드만 | 위치: 성능 지표는 evaluate.py로 계산. 지연 시간과 최대 메모리는 측정하지 않음

### RA-SPEC-§12-08
> - [ ] dev vs locked test 분리, 선택 로그
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-09
> - [ ] 개선 없음 → baseline 유지
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-10
> 예측 schema: origin, cutoff_ts, target_end, horizon, model_id, fold_id, seed, y_true, m_hist, pred_linear, pred_chin, shrink_linear, shrink_chin, mu_raw, mu_calibrated, scale, nu, valid_fraction, train_snapshot_hash, config_hash.
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-11
> 실제 미래 y_true는 null.
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§12-12
> 실현 후 scoring 및 audit.
상태: 구현 | 위치: evaluate.schema, 결과 문서의 체크리스트

### RA-SPEC-§13-01
> 연구 질문: 약신호 금융 시계열에서 baseline-anchored residual 및 CHIN의 명시적 signed interaction에 시간·변수 attention과 공유 반복을 결합하면 OOS 정확도 및 실용적 해석력을 개선하는가? Axial/residual/loop 각각은 선행기술이다.
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-02
> 신규성은 금융 약신호 조건의 결합 설계·검증에서 평가하고 성능이 없으면 negative result를 보고한다.
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-03
> 1. 내부 자료: CHIN v2, CHIN v3.1-Lite, CHIN-XAI 연구 초안; T-CHIN v2 논문/개발 명세(2026-12-18); T-CHIN 예측 성능 원인 분석(2026-12-24).
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-04
> 2. He et al. (2016). Identity Mappings in Deep Residual Networks. ECCV. https://arxiv.org/abs/1603.05027
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-05
> 3. Zhang & Yan (2023). Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting. ICLR. https://github.com/Thinklab-SJTU/Crossformer
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-06
> 4. LG AI Research. EXAONE Tabular 1.0 및 CAST 개요. https://www.lgresearch.ai/blog/view?seq=696 ; https://arxiv.org/abs/2608.25774
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-07
> 5. Gatmiry et al. (2024). Can Looped Transformers Learn to Implement Multi-step Gradient Descent for In-context Learning? https://arxiv.org/abs/2410.08292
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-08
> 6. Campbell & Thompson (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? RFS. https://doi.org/10.1093/rfs/hhm055
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-09
> 7. Welch & Goyal (2008). A Comprehensive Look at the Empirical Performance of Equity Premium Prediction. RFS. https://www.nber.org/papers/w10483
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-10
> 8. Gu, Kelly & Xiu (2020). Empirical Asset Pricing via Machine Learning. RFS. https://doi.org/10.1093/rfs/hhaa009
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-11
> 9. Lengerich et al. (2020). Purifying Interaction Effects with the Functional ANOVA: An Efficient Algorithm for Recovering Identifiable Additive Models. AISTATS. https://proceedings.mlr.press/v108/lengerich20a.html
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-12
> **권고:** 첫 실행 D0 → R0 → R1 → R2-A.
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-13
> R2가 개선하지 않으면 loop 확대 우선순위 없음.
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

### RA-SPEC-§13-14
> 결과가 뒷받침하는 최소 구조를 선택한다.
상태: 전제 | 위치: 연구 포지셔닝, 참고문헌

## RA-PAPER

### RA-PAPER-§초록-01
> RA-TCHIN v2.1: 약신호 금융 시계열을 위한
> 잔차 기반 양축 상호작용 학습
> Residual Axial Temporal CHIN for Weak-Signal
> Multi-Horizon Financial Forecasting
> 연구 논문 초안 | 2026년 12월 24일 | Teacher-free 연구 설계
> 국문 초록
> 금융 수익률 예측은 낮은 신호 대 잡음비와 비정상성, 다중 시계 타깃의 중첩으로 인해 복잡한 신경망이 과
> 거평균을 상회하지 못하는 경우가 많다.
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§초록-02
> 기존 T-CHIN의 실험에서는 조건부 분산 개선에도 불구하고 조건
> 부 평균의 표본외 예측력이 낮았으며, 합성 신호 회수 및 검증 대비 표본외 성능 유지에도 한계가 관찰되었
> 다.
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§초록-03
> 본 연구는 이를 해결하기 위해 과거평균에 대한 잔차 학습과 검증 기반 축소, 시간 및 변수 축으로 분리한
> attention, 명시적 signed 저랭크 상호작용, 선택적 가중치 공유 반복을 결합한 RA-TCHIN을 제안한다.
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§초록-04
> 모든 학습은 관측된 실현 타깃으로 수행하며 지식 증류나 LightGBM 교사를 사용하지 않는다.
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§초록-05
> 합성 신호 및
> null 검정, 시간 순서와 label maturity를 준수한 표본외 평가, 단계적 ablation을 통해 구조별 효용을 검
> 증한다.
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§초록-06
> 성능 우선이며 복잡한 후보가 기준선을 상회하지 못하면 축소 또는 기준선 복귀를 허용한다.
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§초록-07
> 본 논
> 문은 신규 실험 전 연구 초안이며 성능 향상을 입증하지 않는다.
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§초록-08
> 주제어: 금융 시계열, 조건부 평균, 잔차 학습, 양축 attention, CHIN, 가중치 공유
> Abstract
> Financial return forecasting is characterized by weak signals, nonstationarity, and
> overlapping multi-horizon targets. Prior T-CHIN experiments suggest that improved scale
> modeling does not necessarily recover conditional mean predictability. We propose
> RA-TCHIN, a teacher-free residual architecture combining a historical-mean anchor,
> out-of-fold shrinkage, axial temporal and variable attention, explicit signed low-rank
> interactions, and optional weight-tied refinement. The model is trained on realized returns
> without distillation or tree-based teacher targets. Synthetic controls and purged
> walk-forward evaluation are designed to isolate representation, calibration, and
> generalization failures. Predictive accuracy is prioritized over architectural complexity; no
> new empirical performance is claimed in this draft.
> Keywords: financial forecasting; residual shrinkage; axial attention; signed interactions; looped transformer
상태: 전제 | 위치: 연구 요약

### RA-PAPER-§1-01
> 주가의 조건부 평균은 분산에 비해 추정 오차의 영향을 크게 받으며, 표본내 설명력을 높이는 것이 표
> 본외 예측력으로 이어지지 않을 수 있다.
상태: 전제 | 위치: 선행연구

### RA-PAPER-§1-02
> Welch와 Goyal [2], Campbell과 Thompson [3]은 과거
> 평균을 강력한 비교 기준으로 설정한 주식 위험 프리미엄 예측 연구를 제시하였다.
상태: 전제 | 위치: 선행연구

### RA-PAPER-§1-03
> 개별 종목의 일별
> 수익률 예측과 정확히 동일한 문제는 아니지만 기준선 중심 검증의 중요성을 시사한다.
상태: 전제 | 위치: 선행연구

### RA-PAPER-§1-04
> Gu 등 [4]은
> 금융 자료에서 비선형 학습의 가능성을 연구하였다.
상태: 전제 | 위치: 선행연구

### RA-PAPER-§1.1-01
> 기존 내부 연구 [1]의 17개 개발용 OOS window(2007-10-05~2024-12-18), 33개 변수 그룹, 실제 62
> 개 피처 및 mask/age 161개를 이용한 결과는 아래와 같다.
상태: 전제 | 위치: 기존 결과 재인용

### RA-PAPER-§1.1-02
> GARCH 결합은 NLL 격차를 줄였으나 평
> 균 예측의 열위를 완화하지 못하였다.
상태: 전제 | 위치: 기존 결과 재인용

### RA-PAPER-§1.1-03
> 구성 / 시계
> 1일
> 5일
> 20일
> 60일
> 120일
> P3 OOS R²
> -0.017
> -0.013
> -0.094
> -0.105
> -0.086
> Hybrid OOS R²
> -0.018
> -0.020
> -0.048
> -0.126
> -0.140
> P3 NLL - GARCH
> 0.038
> 0.058
> 0.156
> 0.442
> 0.316
> Hybrid NLL - GARCH
> 0.009
> 0.014
> 0.024
> 0.033
> 0.034
> 표 1. 기존 보고서 [1]의 결과 재인용. 새 RA-TCHIN의 실험 결과가 아님.
> 5일 예측 상관은 약 0.055, 1일은 약 0.006으로 보고되었다.
상태: 전제 | 위치: 기존 결과 재인용

### RA-PAPER-§1.1-04
> P3는 검증 우위 64/85건 중 12건만 OOS
> 우위를 유지하였다.
상태: 전제 | 위치: 기존 결과 재인용

### RA-PAPER-§1.1-05
> 합성검증의 P3 신호 회수율(설정 R² 1/3/10%)은 -23/-3/2%, small P1은
> 5/24/38%였다.
상태: 전제 | 위치: 기존 결과 재인용

### RA-PAPER-§1.1-06
> 이는 과도한 진폭, 기저 표현 부족, 탐색 선택 편향 등 여러 원인을 분리 검증할 필요성
> 을 보여준다.
상태: 전제 | 위치: 기존 결과 재인용

### RA-PAPER-§1.1-07
> 기존 합성 실험은 표적 중심 신호와 제한된 seed에 한정된다.
상태: 전제 | 위치: 기존 결과 재인용

### RA-PAPER-§1.2-01
> 본 연구의 기여 후보는 (i) baseline-anchored 잔차 축소에 의한 약신호 위험 제어, (ii) 축분리
> attention 및 signed CHIN 상호작용의 결합, (iii) 표본외 위험·계산 비용·contextual 기여도 분석
> 을 결합한 단계적 검증이다.
상태: 전제 | 위치: 기여 범위

### RA-PAPER-§1.2-02
> 각각의 residual [5], cross-dimension modeling [6], 축 교대
> attention [7], loop [8]은 선행 기법이며 단순 결합만으로 방법론 신규성이 확립되지는 않는다.
상태: 전제 | 위치: 기여 범위

### RA-PAPER-§2-01
> 거래일 t의 고정 cutoff에서 관측 가능한 길이 L의 금융 변수를 행렬로 구성한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-PAPER-§2-02
> 예측 시계 h는 1, 5,
> 20, 60, 120 거래일이며 로그 누적 수익률을 타깃으로 정의한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-PAPER-§2-03
> M은 관측/사용 가능 마스크, A는 마지막 이용 가능 정보의 경과 시간이다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-PAPER-§2-04
> 기업행사가 반영된 가격 정
> 의를 사전에 고정한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-PAPER-§2-05
> 로그수익률 중앙값을 추정할 때 가격 중앙값은 현재 가격에 exp 변환을 곱한
> 값이며 평균 가격과는 구별된다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-PAPER-§2-06
> 60/120일 추세는 누적 수익률 또는 사전 지정한 threshold 기반 방
> 향으로 평가한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-PAPER-§2.1-01
> 변수군
> 예시 및 누수 방지
> 타깃·관련 주가
> 삼성전자, SK하이닉스, NVDA; 거래소 시각 차이와 기업행사 정보
> ETF·시장 지수
> SOXX, SOXL 등; 레버리지/리밸런싱과 휴장 구분
> 거시·원자재
> 환율, 금리, VIX, 공포탐욕, 유가, 금; 공표 시간과 vintage
> 파생 피처
> 수익률, 변동성, 거래량, age, mask; train fold 내부 scaling
> 예를 들어 한국장 종가 직후 예측을 수행한다면 같은 날짜 미국장 종가를 사용할 수 없으므로 마지막
> 확정값만 반영한다.
상태: 자료 없음 | 위치: DEVIATIONS의 기존 승인 항목

### RA-PAPER-§2.1-02
> 미공표·휴장을 zero return으로 오인하지 않고, 미래 정보에 의해 수정된 경제 자
> 료의 vintage 사용을 방지한다.
상태: 구현 | 위치: features.py, run.segment, walk_forward.label_mask

### RA-PAPER-§2.2-01
> 학습 타깃도 당시 관측 가능한 baseline을 사용하며 label 종료 시점이 평가 cutoff보다 늦으면 제외
> 한다.
상태: 구현 | 위치: features.anchor, run.segment

### RA-PAPER-§2.2-02
> 기존 17개의 개발 fold는 반복적인 방법론 선택에 이미 사용된 구간이다.
상태: 구현 | 위치: features.anchor, run.segment

### RA-PAPER-§2.2-03
> 2024-12-19 이후를 잠
> 금 테스트로 유지하고 성숙한 타깃만 평가한다.
상태: 구현 | 위치: features.anchor, run.segment

### RA-PAPER-§3-01
> 그림 1은 전체 아키텍처를 나타낸다.
상태: 구현 | 위치: chin.RATchin

### RA-PAPER-§3-02
> 과거평균, 선형 경로, CHIN을 구분하며 양축 인코더는 CHIN의
> contextual gate에 정보를 제공한다.
상태: 구현 | 위치: chin.RATchin

### RA-PAPER-§3-03
> 반복 공유는 선택 사항이다.
상태: 구현 | 위치: chin.RATchin

### RA-PAPER-§3-04
> 모든 branch는 실제 target에 대
> 해 학습하며 교사는 존재하지 않는다.
상태: 구현 | 위치: chin.RATchin

### RA-PAPER-§3-05
> Point-in-time 금융 이력
> L × F, mask 및 age
> 과거 평균 m
> 실현 완료 label만
> 그룹·시간 토큰
> T × p × d
> Lag basis / exact lag
> 최근 수익률 보존
> Axial residual
> Time → Var → FFN · K회 공유
> Contextual signed CHIN
> 주효과와 signed pair
> Linear skip
> Ridge / Elastic Net
> Baseline + 과거 OOF 축소 잔차
> 다중 시계 μ · 설명 ledger · 선택적 분포
> 그림 1. 제안 아키텍처. 선형 shortcut과 CHIN은 과거 OOF 예측에 기반해 축소된다.
상태: 구현 | 위치: chin.RATchin

### RA-PAPER-§3.1-01
> z는 최근 1/5/20일 수익률 및 변동성 등 직접 표현한 피처이다.
상태: 구현 | 위치: features.shortcuts, run.fit_group(joint, staged)

### RA-PAPER-§3.1-02
> 약한 선형 신호를 보존하고 비선형 잔
> 차는 CHIN으로 모델링한다.
상태: 구현 | 위치: features.shortcuts, run.fit_group(joint, staged)

### RA-PAPER-§3.1-03
> 동시 학습에서 두 경로의 중복 정보가 발생할 수 있으므로 joint fitting
> 과 cross-fitted residual 기반 staged fitting을 비교한다.
상태: 구현 | 위치: features.shortcuts, run.fit_group(joint, staged)

### RA-PAPER-§3.2-01
> e는 과거 OOF baseline 오차, d는 correction이다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-PAPER-§3.2-02
> 이는 제약된 ridge 목적의 최적해이며 두
> branch를 동시에 보정할 때는 joint constrained ridge를 사용한다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-PAPER-§3.2-03
> 하나의 오차에 대해 두 계수를
> 독립 추정 후 합치면 신호를 과대 반영할 수 있다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-PAPER-§3.2-04
> 축소는 과대 진폭을 줄이되 신호를 새로 만들 수 없다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-PAPER-§3.2-05
> 검증 표본 및 국면 변화 때문에 미래 우위를 보
> 장하지 않는다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-PAPER-§3.2-06
> lambda=0은 기준선으로 복귀한다.
상태: 구현 | 위치: shrinkage.py, run.calibrate

### RA-PAPER-§4-01
> 입력은 시간 patch T와 변수 그룹 p를 축으로 갖는다.
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-PAPER-§4-02
> 각 patch의 시간 및 변수 embedding,
> availability와 age를 보존한다.
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-PAPER-§4-03
> 일별 토큰 또는 5일 non-overlap patch를 비교한다.
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-PAPER-§4.1-01
> 시간 attention은 Bp개의 길이 T sequence, 변수 attention은 BT개의 길이 p sequence를 처리한
> 다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.1-02
> 배치의 서로 다른 origin은 섞지 않는다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.1-03
> 모든 key가 결측인 경우 dummy key를 열고 invalid
> query 결과를 0으로 마스킹한다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.1-04
> 최종 origin 예측에 한해 과거 window 내부 bidirectional
> attention을 허용한다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.1-05
> 시간별 보조 타깃이 있다면 causal mask가 필요하다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.1-06
> EXAONE Tabular의 sample/feature 교대 attention [7]에서 착안하지만 여기서 행은 독립
> sample이 아닌 시간이며 ICL이나 pretrained 모델은 사용하지 않는다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.1-07
> Crossformer [6]의
> cross-time/cross-dimension과 관련된다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.1-08
> 시차를 포함한 변수간 동적 관계를 학습한다는 가설이지
>  인과 해석은 아니다.
상태: 구현 | 위치: axial.AxialBlock

### RA-PAPER-§4.2-01
> p / T
> joint scores
> axial scores
> 이론 비율
> 33 / 120
> 15,681,600
> 605,880
> 25.88x
> 33 / 24
> 627,264
> 45,144
> 13.89x
> 표 2. head당 score 수의 비교. 실제 속도 비율이 아니며 projection/FFN 비용은 별도.
상태: 코드만 | 위치: cost.sdpa_profile. 측정하지 않음

### RA-PAPER-§4.3-01
> 기본 K=1, 공유 K=2/3 및 동일 깊이 untied 비교. 초기 입력 anchor는 선택적 heuristic이다.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-PAPER-§4.3-02
> 가중
> 치 공유는 파라미터를 감소시킬 수 있으나 연산 및 activation은 반복되는 만큼 증가한다.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-PAPER-§4.3-03
> ICL에서의
> loop 이론 [8]을 금융 예측 근거로 해석하지 않는다.
상태: 구현 | 위치: axial.SharedAxialEncoder, UntiedAxialEncoder

### RA-PAPER-§5-01
> 기존 CHIN의 명시적 signed interaction을 유지한다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-PAPER-§5-02
> 고정 lag basis는 관측 mask로 정규화하며
> 직접 최근 수익률 shortcut을 보존한다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-PAPER-§5-03
> basis 표현력을 exact signal projection으로 먼저 검증한
> 다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-PAPER-§5-04
> c는 양축 인코더의 masked pooled context로, signed gate는 tanh로 제한한다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-PAPER-§5-05
> lag basis
> R=4/8, pair rank 2/4, 33개 변수의 528개 pair 중 초기 10~30개를 도메인 또는 train-only
> screening으로 구성한다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-PAPER-§5-06
> Pair가 성능을 개선하기 전에는 고차 항을 추가하지 않는다.
상태: 구현 | 위치: basis.py, chin.py, linear.screen_pairs

### RA-PAPER-§5.1-01
> s는 train에서 정한 시계별 scale, label mask는 maturity를 나타낸다.
상태: 구현 | 위치: training.fit

### RA-PAPER-§5.1-02
> 시계별 MSE가 기본 목적이
> 며 Huber는 보조 후보이다.
상태: 구현 | 위치: training.fit

### RA-PAPER-§5.1-03
> L2 및 group penalty는 약신호 조건에서 분산을 제어한다.
상태: 구현 | 위치: training.fit

### RA-PAPER-§5.1-04
> 축소 계수는
> 모델 파라미터와 별도로 과거 OOF에서 추정한다.
상태: 구현 | 위치: training.fit

### RA-PAPER-§5.1-05
> 실제 타깃 외에 teacher supervision은 사용하지
> 않는다.
상태: 구현 | 위치: training.fit

### RA-PAPER-§5.2-01
> Pure variant는 실현값으로 scale head를 직접 학습한다.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-PAPER-§5.2-02
> 선택적 GARCH scale은 독립 추정기이며
> 평균 예측 교사가 아니다.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-PAPER-§5.2-03
> Student-t scale과 표준편차는 다르므로 변환이 필요하며 다중 시계
> variance aggregation은 조건부 covariance 가정을 고려한다.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-PAPER-§5.2-04
> Mean freeze 후 NLL 적합 및
> joint NLL을 비교하고 MSE가 악화되면 joint를 배제한다.
상태: 코드만 | 위치: scale.py (R4). 앞 단계가 채택되지 않아 실행하지 않음

### RA-PAPER-§6.1-01
> 예측별 주효과 및 pair contribution을 합산할 수 있지만 contextual gate가 모든 변수에 의존할 경
> 우 implicit 고차 효과가 존재한다.
상태: 구현 | 위치: ledger.py

### RA-PAPER-§6.1-02
> 따라서 이는 순수 functional ANOVA [9] 또는 인과 기여가 아니
> 다.
상태: 구현 | 위치: ledger.py

### RA-PAPER-§6.1-03
> Static gate와 context gate를 비교하고 전체 forward를 재수행한 masking sensitivity를 별도
>  기록한다.
상태: 구현 | 위치: ledger.py

### RA-PAPER-§6.1-04
> Attention weight를 변수 중요도 또는 SHAP과 동일하게 취급하지 않는다.
상태: 구현 | 위치: ledger.py

### RA-PAPER-§6.2-01
> ID
> 구성
> 검증 목적
> B0/B1/B2
> 과거평균·zero, Ridge/ARIMAX, GARCH 등
> 기본 비교
> D0
> 기존 OOF 예측에 축소 적용
> 진폭 진단
> R0
> baseline + linear skip
> 약신호 최소 모델
> R1
> R0 + signed CHIN(no attention)
> 상호작용 가치
> R2-T/V
> Time-only / Variable-only
> 축별 효과
> R2-A
> 양축 K=1
> 추가 성능
> R3
> 공유 K=2/3 및 untied
> 반복/공유 분리
> R4
> 고차 및 확률 head
> 선행 통과 후
> LightGBM은 필수가 아니며 독립적인 benchmark로만 허용된다.
상태: 구현 | 위치: run.py, evaluate.py

### RA-PAPER-§6.2-02
> 가능한 경량 시계열
> Transformer를 동일 split, 예산 및 타깃으로 비교한다.
상태: 사용자 제외 | 위치: 기존 결과 사용. DEVIATIONS

### RA-PAPER-§6.2-03
> Single horizon에서 실패 원인을 검증한 후
>  multi-horizon 공유와 negative transfer를 별도 평가한다.
상태: 구현 | 위치: run.py, evaluate.py

### RA-PAPER-§6.3-01
> 설정 신호 강도는 0/1/3/10%. null, recent 5일 선형, cross-lag pair, regime sign reversal, 비선
> 형 lag 조합을 구성한다.
상태: 구현 | 위치: synthetic.py

### RA-PAPER-§6.3-02
> 알려진 oracle S는 평가 기준일 뿐 교사가 아니다.
상태: 구현 | 위치: synthetic.py

### RA-PAPER-§6.3-03
> 3% 신호 회수율 50%를
> 초기 진단 heuristic으로 삼고 seed 및 복수 fold에서 변동성을 보고한다.
상태: 사용자 제외 | 위치: 시드는 1개, 복수 fold는 유지. DEVIATIONS

### RA-PAPER-§6.3-04
> 기준 미달은 모델 구조를
> 더 복잡하게 할 사유가 아니라 표현과 학습 실패를 점검할 근거이다.
상태: 구현 | 위치: synthetic.py

### RA-PAPER-§7.1-01
> Outer origin에서 label maturity를 만족한 train만 허용한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-02
> Inner chronological
> train/validation/OOF calibration을 구분하고 각 boundary에서 미성숙 label을 purge한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-03
> Outer test 시작 전에 구조 및 계수를 고정하며 과거 window 입력의 중첩과 target overlap을 구분
> 한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-04
> 기존 17개 OOS fold는 개발용으로 사용하고 2024-12-19 이후의 잠금 테스트는 최종 후보에 한
> 번만 실시한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-05
> 주평가는 시계별 pooled OOS R²와 MSE ratio이다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-06
> Raw 및 calibrated output, slope,
> correlation, 진폭 및 fold별 tail loss를 함께 기록한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-07
> 중첩 타깃을 고려한 paired moving-block
> bootstrap 또는 HAC/DM을 사용하되 긴 시계의 검정력 한계를 명시한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-08
> Nested 예측에서 DM 해
> 석의 한계가 있어 적절한 조건에서 Clark-West를 보조 사용한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-09
> 복수 비교는 사전 지정 primary 또
> 는 Holm 보정으로 통제한다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.1-10
> 위기 구간 포함이 primary이다.
상태: 구현 | 위치: run.run_fold, evaluate.py, configs/ra_tchin.yaml

### RA-PAPER-§7.2-01
> 항목
> 초기 후보
> 이력 / 시간 patch
> 120거래일 / 24 또는 120
> embedding / head
> 16 또는 32 / 1 또는 2
> lag basis / pair rank
상태: 구현 | 위치: configs/ra_tchin.yaml, cost.py, serving.py

### RA-PAPER-§4-04
> 반복 깊이 K / pair budget
상태: 구현 | 위치: features.TOKENS, slot_table, axial.GroupTokenizer

### RA-PAPER-§1-05
> 학습 및 자원
> AdamW, batch 16~64, RTX 4070 Ti 12GB 목표
> 실측 전 후보값이며 하드웨어 적합을 보장하지 않는다.
상태: 전제 | 위치: 선행연구

### RA-PAPER-§1-06
> 파라미터, peak VRAM, 학습 wall-clock, 추
> 론 p50/p95/p99, batch1 및 일일 갱신 비용을 동일 환경에서 측정한다.
상태: 전제 | 위치: 선행연구

### RA-PAPER-§1-07
> 동일 trial budget과 early
> stopping을 사용하며 loop는 성능/비용 개선이 확인될 때만 채택한다.
상태: 전제 | 위치: 선행연구

### RA-PAPER-§7.3-01
> 과거평균보다 positive OOS R², 이전 단계 대비 loss 감소, 여러 window 개선 안정성 및 비용을 기
> 준으로 후보를 채택한다.
상태: 구현 | 위치: evaluate.aggregate

### RA-PAPER-§7.3-02
> 통계적 기준 및 aggregate weight를 실험 전에 고정한다.
상태: 구현 | 위치: evaluate.aggregate

### RA-PAPER-§7.3-03
> 불확실한 개선을
> 확정적으로 주장하지 않는다.
상태: 구현 | 위치: evaluate.aggregate

### RA-PAPER-§7.3-04
> 개선이 없으면 R0 또는 historical mean으로 복귀한다.
상태: 구현 | 위치: evaluate.aggregate

### RA-PAPER-§7.3-05
> XAI 및 분포
> 성능은 평균 성능을 대신하지 않는다.
상태: 구현 | 위치: evaluate.aggregate

### RA-PAPER-§8-01
> RA-TCHIN은 기존 T-CHIN의 평균 예측 실패를 진폭, 표현, 선택편향 및 복잡도 문제로 분리하여,
> baseline-anchored residual shrinkage와 시간·변수 양축 attention, signed CHIN을 결합하는
> teacher-free 후보를 제시한다.
상태: 전제 | 위치: 결론, 한계

### RA-PAPER-§8-02
> 가중치 공유 반복 및 고차 항은 선택적이며 성능 증거가 없을 경우 제
> 외한다.
상태: 전제 | 위치: 결론, 한계

### RA-PAPER-§8-03
> 제안 구조는 높은 예측 정확도를 목표로 하지만 유한 표본과 국면 이동 하에서 우위를 보장하
> 지 않는다.
상태: 전제 | 위치: 결론, 한계

### RA-PAPER-§8-04
> 특히 단일 종목의 일별 자료에서 장기 시계 관측의 중첩은 유효 정보량을 제한한다.
상태: 전제 | 위치: 결론, 한계

### RA-PAPER-§8-05
> 향후 연구는 기존 OOF 축소 진단, 선형 shortcut, CHIN pair, axial block 순으로 실행한다.
상태: 전제 | 위치: 결론, 한계

### RA-PAPER-§8-06
> 기존
> 보고서에서 제시된 실패 수치는 연구 동기일 뿐 본 모델의 실험 결과가 아니다.
상태: 전제 | 위치: 결론, 한계

### RA-PAPER-§8-07
> 신규 실험 결과, 실제
> 계산 비용, 잠금 테스트 성과 및 설명 안정성은 실행 이후에만 기재한다.
상태: 전제 | 위치: 결론, 한계

### RA-PAPER-§참고문헌-01
> 참고문헌
> [1] 내부 연구 자료. CHIN v2, CHIN v3.1-Lite, CHIN-XAI; T-CHIN v2 개발 및 논문 초안(2026-12-18); T-CHIN 예측 성능 원
> 인 분석(2026-12-24).
> [2] Welch, I. & Goyal, A. (2008). A Comprehensive Look at the Empirical Performance of Equity Premium 
> Prediction. Review of Financial Studies. https://www.nber.org/papers/w10483
> [3] Campbell, J.Y. & Thompson, S.B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything 
> Beat the Historical Average? RFS. doi:10.1093/rfs/hhm055.
> [4] Gu, S., Kelly, B. & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. RFS. 
> doi:10.1093/rfs/hhaa009.
> [5] He, K. et al. (2016). Identity Mappings in Deep Residual Networks. ECCV. https://arxiv.org/abs/1603.05027
> [6] Zhang, Y. & Yan, J. (2023). Crossformer: Transformer Utilizing Cross-Dimension Dependency for 
> Multivariate Time Series Forecasting. ICLR. https://github.com/Thinklab-SJTU/Crossformer
> [7] LG AI Research. EXAONE Tabular 1.0 및 CAST 개요. https://www.lgresearch.ai/blog/view?seq=696 ;
> https://arxiv.org/abs/2608.25774
> [8] Gatmiry, K. et al. (2024). Can Looped Transformers Learn to Implement Multi-step Gradient Descent for
> In-context Learning? https://arxiv.org/abs/2410.08292
> [9] Lengerich, B. et al. (2020). Purifying Interaction Effects with the Functional ANOVA: An Efficient Algorithm
> for Recovering Identifiable Additive Models. AISTATS. https://proceedings.mlr.press/v108/lengerich20a.html
상태: 전제 | 위치: 참고문헌

### RA-PAPER-§재현성-01
> 재현성: 별도 RA-TCHIN v2.1 개발 및 실험 명세에 코드 스켈레톤, 데이터 계약, config, 실험 단계와 저장 schema를 명시하였다.
상태: 구현 | 위치: configs/ra_tchin.yaml, evaluate.schema
