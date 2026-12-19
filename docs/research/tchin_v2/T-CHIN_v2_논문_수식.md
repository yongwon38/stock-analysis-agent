# T-CHIN v2 논문 수식 (이미지 수식 전사)

`T-CHIN_v2_논문초안.pdf`에서 **이미지로 삽입되어 텍스트로 추출되지 않은 수식** 목록이다. 각 쪽을 렌더링해 직접 읽고 전사했다. PDF의 이미지 수는 p.3 2개, p.4 4개, p.5 9개, p.6 2개, p.7 6개, p.8 2개, p.9 1개(합계 26개)이며, 아래 26개 항목과 1:1로 대응한다(p.1, p.2, p.10에는 이미지 수식 없음).

원칙: 원문을 임의로 생략·단순화·변경하지 않는다. 각 항목은 다음 중 하나다.
- (a) 명세 md에 같은 수식이 있으면 `명세 §x.x의 식과 동일` + 명세 LaTeX 원문 인용.
- (b) 없거나 표기가 다르면 논문 이미지의 LaTeX 전사 + `전사 확신: 높음|불확실`. 명세에 대응 식이 있으면 표기 차이를 함께 적는다(차이를 해소하지 않음).

제목 형식: `## p.N — <직전 원문 문장 일부>`. `식 이름`은 `REQUIREMENTS.md`의 `수식:` 줄이 가리키는 이름이다.

---

## p.3 — 모든 설명변수는 당시 이용 가능한 정보집합에 대한 가측 변수로 구성한다.
- 식 이름: 첫째 수식 (X, y)
- 관련 요구사항: PAPER-§2.1-02, SPEC-§1-03
- (b) 전사:

```latex
\mathbf X_{a,t}\in\mathbb R^{L\times p},\qquad y_{a,t,h}=\log\left(P_{a,t+h}/P_{a,t}\right),\qquad h\in\mathcal H
```

- 전사 확신: 높음
- 명세 대응: 명세 §1의 식과 같은 대상. 명세는 X를 성분 `[x_{a,t-\ell,j}]_{\ell=0}^{L-1}{}_{j=1}^{p}`로 명시하고 `h\in\mathcal H`를 쓰지 않는다. 명세 원문:

```latex
\mathbf X_{a,t}=[x_{a,t-\ell,j}]_{\ell=0}^{L-1}{}_{j=1}^{p}\in\mathbb R^{L\times p},
\qquad y_{a,t,h}=\log (P_{a,t+h}/P_{a,t}).
```

## p.3 — 데이터 커버리지·이용 권한은 착수 시 검증한다. (§2.3 제목 바로 아래, "e_a는 자산·산업의 조건부 표현이다." 앞)
- 식 이름: 둘째 수식 (ŷ = F_θ)
- 관련 요구사항: PAPER-§2.3-01, SPEC-§7-01
- (b) 전사:

```latex
\widehat y_{a,t,h}=F_\theta(\mathbf X_{a,t},e_a,h)
```

- 전사 확신: 높음
- 명세 대응: 명세 §7 본문 `**Panel 학습 우선:** F_θ(X_{a,t},e_a,h)`(LaTeX 수식 블록 아님).

## p.4 — 비선형 단변량 기저는 학습 참조에서 중심화하고, 필요시 시간 투영 u도 경로 참조분포에서 중심화한다.
- 식 이름: z, u 수식
- 관련 요구사항: PAPER-§3.1-02, SPEC-§2.1-02
- (a) 명세 §2.1의 식과 동일. 명세 원문:

```latex
z_{t,j,a,b}=\sum_{\ell=0}^{L-1}\psi_a(\ell)\widetilde b_{jb}(x_{t-\ell,j}),\quad
u_{t,j,r}=\sum_{a,b}W_{j,r,a,b}z_{t,j,a,b}.
```

## p.4 — 변수 인코더의 교차 혼합을 제한하면 최종 상호작용의 변수 그룹 정체성을 유지할 수 있다. (§3.2 제목 아래 첫째 식)
- 식 이름: 2차 상호작용 수식
- 관련 요구사항: PAPER-§3.2-01, SPEC-§2.2-01
- (b) 전사:

```latex
I_{jk,h,t}=\sum_{r=1}^{R}\alpha_{jk,h,r}u_{t,j,r}u_{t,k,r}
```

- 전사 확신: 높음
- 명세 대응: 명세 §2.2 첫째 식과 같은 우변. 명세는 좌변을 `I^{(2)}_{jk,h,t}`로 표기한다. 명세 원문(해당 줄): `I^{(2)}_{jk,h,t}=\sum_{r=1}^{R}\alpha_{jk,h,r}u_{t,j,r}u_{t,k,r},\quad`

## p.4 — 변수 인코더의 교차 혼합을 제한하면 최종 상호작용의 변수 그룹 정체성을 유지할 수 있다. (§3.2 제목 아래 둘째 식)
- 식 이름: 3차 상호작용 수식
- 관련 요구사항: PAPER-§3.2-01, SPEC-§2.2-01
- (b) 전사:

```latex
I_{jkl,h,t}=\sum_{r=1}^{R}\alpha_{jkl,h,r}u_{t,j,r}u_{t,k,r}u_{t,l,r}
```

- 전사 확신: 높음
- 명세 대응: 명세 §2.2 둘째 식과 같은 우변. 명세는 좌변을 `I^{(3)}_{jkl,h,t}`로 표기한다. 명세 원문(해당 줄): `I^{(3)}_{jkl,h,t}=\sum_{r=1}^{R}\alpha_{jkl,h,r}u_{t,j,r}u_{t,k,r}u_{t,l,r}.`

## p.4 — rank 제약은 계산 비용을 줄이지만 실제 효과의 복잡한 lag shape를 놓칠 수 있어 Full 대조군을 둔다. (§3.3 제목 아래)
- 식 이름: 국면 조건부 signed mixture 수식
- 관련 요구사항: PAPER-§3.3-01, SPEC-§2.3-01
- (b) 전사:

```latex
I_{jk,h,t}=\sum_r\left[\alpha^{0}_{jk,h,r}+\sum_m\gamma_{jk,h,r,m}\widetilde g_m(c_t^{-jk})\right]u_{t,j,r}u_{t,k,r}
```

- 전사 확신: 높음
- 명세 대응: 명세 §2.3의 식과 같은 구조. 명세는 `\alpha^{(0)}_{jk,h,r}`(괄호 있는 위첨자)로 표기한다. 명세 원문:

```latex
I_{jk,h,t}=\sum_r \left[\alpha^{(0)}_{jk,h,r}+\sum_m\gamma_{jk,h,r,m}\widetilde g_m(c_t^{-jk})\right]u_{t,j,r}u_{t,k,r}.
```

## p.5 — 독립 정규분포 prior에 대응하는 MAP 정칙화를 적용할 수 있다.
- 식 이름: β, Ω_H 수식
- 관련 요구사항: PAPER-§4.1-03, SPEC-§3.1-02
- (b) 전사:

```latex
\beta_{S,h}=\overline\beta_S+\delta_{S,h},\qquad \Omega_H=\sum_{S,h}\|\delta_{S,h}\|_2^2/(2\tau_S^2)
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.1 둘째 식은 분포 파라미터 첨자 d를 포함한다. 명세 원문:

```latex
\beta_{d,S,h}=\overline\beta_{d,S}+\delta_{d,S,h},\quad
\Omega_H=\sum_{d,S,h}\|\delta_{d,S,h}\|_2^2/(2\tau_{d,S}^2).
```

## p.5 — 독립 정규분포 prior에 대응하는 MAP 정칙화를 적용할 수 있다. (이어지는 둘째 식)
- 식 이름: η 수식
- 관련 요구사항: PAPER-§4.1-03, SPEC-§3.1-01
- (b) 전사:

```latex
\eta_{d,h}=b_{d,h}+\sum_S\left(\overline F_{d,S}+\Delta F_{d,S,h}\right)+G_{d,h},\qquad d\in\{\mu,s\}
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.1 첫째 식은 `\eta_{d,h}(X)`, `S\in\mathcal S`, 인자 `(X_S)`, `G_{d,h}(X)`를 명시한다. 명세 원문:

```latex
\eta_{d,h}(X)=b_{d,h}+\sum_{S\in\mathcal S}\left(\overline F_{d,S}(X_S)+\Delta F_{d,S,h}(X_S)\right)+G_{d,h}(X),
```

## p.5 — 독립 정규분포 prior에 대응하는 MAP 정칙화를 적용할 수 있다. (§4.2 제목 아래 첫째 식)
- 식 이름: Student-t 분포 수식
- 관련 요구사항: PAPER-§4.2-01, SPEC-§3.2-01
- (b) 전사:

```latex
Y_{t,h}\mid\mathcal F_t\sim t_{\nu_h}(\mu_{t,h},\sigma_{t,h}),\qquad \mu=\eta_{\mu,h},\qquad \sigma=\exp(\eta_{s,h})
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.2 첫째 식은 자산 첨자 a를 포함하고 ν_h 정의를 같은 식에 둔다. 명세 원문:

```latex
Y_{a,t,h}|\mathcal F_t\sim t_{\nu_h}(\mu_{a,t,h},\sigma_{a,t,h}),\quad
\mu=\eta_{\mu,h},\quad \sigma=\exp(\eta_{s,h}),\quad \nu_h=2+\operatorname{softplus}(d_h).
```

## p.5 — 독립 정규분포 prior에 대응하는 MAP 정칙화를 적용할 수 있다. (§4.2 제목 아래 둘째 식)
- 식 이름: ν_h, Var 수식
- 관련 요구사항: PAPER-§4.2-01, PAPER-§4.2-02, SPEC-§3.2-01, SPEC-§3.2-03
- (b) 전사:

```latex
\nu_h=2+\operatorname{softplus}(d_h),\qquad \operatorname{Var}(Y\mid\mathcal F_t)=\sigma_h^2\nu_h/(\nu_h-2)
```

- 전사 확신: 높음
- 명세 대응: `\nu_h=2+\operatorname{softplus}(d_h)`는 명세 §3.2 첫째 식에 있다. 분산 식은 명세에 LaTeX로 없고 본문 "표준편차는 σ√(ν/(ν−2))"(SPEC-§3.2-03)가 대응한다.

## p.5 — 극단적 scale을 방지할 수치적 제약과 학습 안정성은 비교 실험한다.
- 식 이름: ℓ_h 수식
- 관련 요구사항: PAPER-§4.2-04, SPEC-§3.2-07
- (b) 전사:

```latex
\ell_h=\log\sigma_h+\frac{\nu_h+1}{2}\log\left(1+\frac{(y_h-\mu_h)^2}{\nu_h\sigma_h^2}\right)+C(\nu_h)
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.2의 ℓ_h 식은 상수항을 C(ν_h)로 묶지 않고 풀어 쓴다(다음 항목의 C(ν)와 합치면 같은 식). 명세 원문:

```latex
\ell_h=\log\sigma_h+\frac{\nu_h+1}{2}\log\left(1+\frac{(y_h-\mu_h)^2}{\nu_h\sigma_h^2}\right)
+\frac12\log(\nu_h\pi)+\log\Gamma(\nu_h/2)-\log\Gamma((\nu_h+1)/2).
```

## p.5 — 극단적 scale을 방지할 수치적 제약과 학습 안정성은 비교 실험한다. (이어지는 둘째 식)
- 식 이름: C(ν) 수식
- 관련 요구사항: PAPER-§4.2-04, SPEC-§3.2-07
- (b) 전사:

```latex
C(\nu)=\frac12\log(\nu\pi)+\log\Gamma(\nu/2)-\log\Gamma((\nu+1)/2)
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.2 ℓ_h 식의 둘째 줄 `+\frac12\log(\nu_h\pi)+\log\Gamma(\nu_h/2)-\log\Gamma((\nu_h+1)/2).`에 ν=ν_h로 대응.

## p.5 — 극단적 scale을 방지할 수치적 제약과 학습 안정성은 비교 실험한다. (이어지는 셋째 식)
- 식 이름: 𝓛 수식
- 관련 요구사항: PAPER-§4.2-04, SPEC-§3.2-08
- (b) 전사:

```latex
\mathcal L=\sum_h w_h\frac{\sum_{a,t}m_{a,t,h}\ell_h}{\sum_{a,t}m_{a,t,h}}+\lambda_H\Omega_H+\lambda_2\Omega_2+\lambda_3\Omega_3+\lambda_L\Omega_L+\lambda_G\Omega_G
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.2의 목적함수는 `\min_\theta`를 붙이고 정칙화 항을 `\lambda_H\Omega_H+\lambda_G\Omega_G+\lambda_2\Omega_2+\lambda_3\Omega_3+\lambda_L\Omega_L` 순서로 쓴다(항의 집합은 같다). 명세 원문:

```latex
\min_\theta \mathcal L=\sum_h w_h\frac{\sum_{a,t}m_{a,t,h}\ell_h}{\sum_{a,t}m_{a,t,h}}+
\lambda_H\Omega_H+\lambda_G\Omega_G+\lambda_2\Omega_2+\lambda_3\Omega_3+\lambda_L\Omega_L.
```

## p.5 — 과제 간 실제 열화와 그래디언트 충돌이 동시에 나타날 때만 PCGrad 등 [7]을 후보로 추가한다. (§4.3 제목 아래 첫째 식)
- 식 이름: 가격 중앙값·상승확률 수식
- 관련 요구사항: PAPER-§4.3-01, SPEC-§3.2-04
- (b) 전사:

```latex
\widehat P^{(0.5)}_{t+h}=P_t\exp(\mu_h),\qquad \Pr(Y_{t,h}>0)=1-F_{\nu_h}(-\mu_h/\sigma_h)
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.2 본문 "가격 중앙값 P_t exp(μ), 상승확률 1−F_ν(−μ/σ)"(LaTeX 수식 블록 아님, SPEC-§3.2-04).

## p.5 — 과제 간 실제 열화와 그래디언트 충돌이 동시에 나타날 때만 PCGrad 등 [7]을 후보로 추가한다. (§4.3 제목 아래 둘째 식)
- 식 이름: 분위수 수식
- 관련 요구사항: PAPER-§4.3-01, SPEC-§3.2-04
- (b) 전사:

```latex
Q_{Y_h}(q)=\mu_h+\sigma_hF^{-1}_{\nu_h}(q)
```

- 전사 확신: 높음
- 명세 대응: 명세 §3.2 본문 "수익률 분위수 μ+σF_ν^{-1}(q)"(LaTeX 수식 블록 아님, SPEC-§3.2-04).

## p.6 — Student-t 위치 헤드의 음의 그래디언트는 다음과 같다.
- 식 이름: 의사잔차 r_{t,h} 수식
- 관련 요구사항: PAPER-§5.1-02, SPEC-§4-01
- (b) 전사:

```latex
r_{t,h}=-\partial_\mu\ell_h=\frac{(\nu_h+1)(y_h-\mu_h)}{\nu_h\sigma_h^2+(y_h-\mu_h)^2}
```

- 전사 확신: 높음
- 명세 대응: 명세 §4의 식과 같은 형태. 명세는 `\ell_{t,h}`, `y_{t,h}`, `\mu_{t,h}`, `\sigma_{t,h}`로 첨자 t를 명시한다. 명세 원문:

```latex
r_{t,h}=-\partial_{\mu}\ell_{t,h}=\frac{(\nu_h+1)(y_{t,h}-\mu_{t,h})}{\nu_h\sigma_{t,h}^2+(y_{t,h}-\mu_{t,h})^2}.
```

## p.6 — Student-t 위치 헤드의 음의 그래디언트는 다음과 같다. (이어지는 둘째 식)
- 식 이름: φ_m, A_{m,h} 수식
- 관련 요구사항: PAPER-§5.1-02, SPEC-§4-02
- (b) 전사:

```latex
\phi_m(X_t)=\prod_{j\in S_m}\widetilde u_{t,j,r_j},\qquad A_{m,h}=\frac{|\sum_t\omega_t r_{t,h}\phi_m(X_t)|}{\sqrt{\sum_t\omega_t\phi_m(X_t)^2+\varepsilon}}
```

- 전사 확신: 높음
- 명세 대응: A_{m,h} 부분은 명세 §4의 식과 같은 형태. 표기 차이: 논문 이미지의 ε 글꼴을 `\varepsilon`으로 전사했고, 명세는 `\epsilon`으로 쓴다. φ_m 정의는 명세 §4 본문 "각 후보 atom φ_m = ∏_{j∈S_m}ũ_{t,j,r_j} (또는 지역 window)"(SPEC-§4-02)에 있다. 명세 원문:

```latex
A_{m,h}=\frac{|\sum_t\omega_t r_{t,h}\phi_m(X_t)|}{\sqrt{\sum_t\omega_t\phi_m(X_t)^2+\epsilon}}.
```

## p.7 — 순수 효과는 이 독립 참조 아래 정제된 경우에만 주장하며 실제 시장 결합분포의 직교성·인과성을 뜻하지 않는다 [5].
- 식 이름: μ 분해 수식
- 관련 요구사항: PAPER-§6.1-03, SPEC-§6.1-01
- (b) 전사:

```latex
\mu_{t,h}=b_h+\sum_S F_{S,h}(X_S)+G_h(X)
```

- 전사 확신: 높음
- 명세 대응: 명세 §6.1 본문 "분해 가능한 location output f=μ=b+Σ_S F_S(X_S)+G(X)."(LaTeX 수식 블록 아님, 첨자 t,h 없음).

## p.7 — 순수 효과는 이 독립 참조 아래 정제된 경우에만 주장하며 실제 시장 결합분포의 직교성·인과성을 뜻하지 않는다 [5]. (이어지는 둘째 식)
- 식 이름: D, TLIC 수식
- 관련 요구사항: PAPER-§6.1-03, SPEC-§6.1-03
- (b) 전사:

```latex
D_{S,t,h}=F_{S,h}(X_S)-F_{S,h,0},\qquad \mathrm{TLIC}_{S,t,h}=D_{S,t,h}
```

- 전사 확신: 높음
- 명세 대응: 명세 §6.1 첫째 식은 첨자 t,h 없이 `D_S`, `F_S`, `F_{S,0}`로 쓴다. 명세 원문: `D_S=F_S(X_S)-F_{S,0},\qquad \mathrm{TLIC}_{S,t,h}=D_S,`

## p.7 — 순수 효과는 이 독립 참조 아래 정제된 경우에만 주장하며 실제 시장 결합분포의 직교성·인과성을 뜻하지 않는다 [5]. (이어지는 셋째 식)
- 식 이름: TLFC 수식
- 관련 요구사항: PAPER-§6.1-03, SPEC-§6.1-04
- (b) 전사:

```latex
\mathrm{TLFC}_{j,t,h}=\sum_{S:j\in S}D_{S,t,h}/|S|,\qquad \mu-\mu_0=\sum_j\mathrm{TLFC}_{j,t,h}+D_{\mathrm{ctx}}
```

- 전사 확신: 높음
- 명세 대응: 명세 §6.1 둘째 식은 `D_S`, `D_{context}`로 쓴다. 명세 원문:

```latex
\mathrm{TLFC}_{j,t,h}=\sum_{S:j\in S}D_S/|S|,\qquad
\mu-\mu_0=\sum_j\mathrm{TLFC}_{j,t,h}+D_{context}.
```

## p.7 — log-scale head에도 별도 기여도를 계산한다. 기본 항과 context의 차이를 모두 포함해야 완전성이 성립한다. (§6.2 제목 아래 첫째 식)
- 식 이름: TCFS, TCSI 수식
- 관련 요구사항: PAPER-§6.2-01, SPEC-§6.2-01
- (a) 명세 §6.2의 식과 동일. 명세 원문:

```latex
\mathrm{TCFS}_{j,\ell,t,h}=\frac{\partial\mu_{t,h}}{\partial x_{t-\ell,j}},\qquad
\mathrm{TCSI}_{jk,t}^{(h)}(\ell,m)=\frac{\partial^2\mu_{t,h}}{\partial x_{t-\ell,j}\partial x_{t-m,k}}.
```

## p.7 — log-scale head에도 별도 기여도를 계산한다. 기본 항과 context의 차이를 모두 포함해야 완전성이 성립한다. (§6.2 제목 아래 둘째 식)
- 식 이름: H^FD 수식
- 관련 요구사항: PAPER-§6.2-01, SPEC-§6.2-04
- (b) 전사:

```latex
H^{\mathrm{FD}}_{jk}=\frac{f_{++}-f_{+-}-f_{-+}+f_{--}}{4\delta_j\delta_k}
```

- 전사 확신: 높음
- 명세 대응: 명세 §6.2의 식과 같은 형태. 표기 차이: 논문 이미지는 위첨자 FD를 정체(upright, `\mathrm{FD}`)로 쓰고, 명세는 이탤릭 `H^{FD}`로 쓴다. 명세 원문:

```latex
H^{FD}_{jk}=\frac{f_{++}-f_{+-}-f_{-+}+f_{--}}{4\delta_j\delta_k}.
```

## p.7 — 명시적 basis와 달리 pooled TCN의 gradient는 정확한 lag contribution이 아니다. (§6.3 제목 아래)
- 식 이름: D_S^price 수식
- 관련 요구사항: PAPER-§6.3-01, SPEC-§6.3-01
- (b) 전사:

```latex
D_S^{\mathrm{price}}=P_t\frac{\exp(\mu)-\exp(\mu_0)}{\mu-\mu_0}D_S
```

- 전사 확신: 높음
- 명세 대응: 명세 §6.3 식의 첫 부분과 같은 형태. 표기 차이: 논문 이미지는 `\exp(\mu)-\exp(\mu_0)`처럼 괄호를 쓰고(명세는 `\exp\mu-\exp\mu_0`), 위첨자 price를 정체로 쓴다. 명세의 둘째 부분 `\widehat P_{t+h}^{(.5)}=P_t e^{\mu_0}+\sum_S D_S^{price}+D_{context}^{price}`는 논문에 없다. 명세 원문:

```latex
D_S^{price}=P_t\frac{\exp\mu-\exp\mu_0}{\mu-\mu_0}D_S,
\qquad \widehat P_{t+h}^{(.5)}=P_t e^{\mu_0}+\sum_S D_S^{price}+D_{context}^{price}.
```

## p.8 — 시간순 OOF 교사 예측을 이용한 증류 모델과 기본 예측을 T-CHIN으로 보정하는 Hybrid를 별도 실험한다.
- 식 이름: Hybrid 수식
- 관련 요구사항: PAPER-§7.1-03, SPEC-§7-10
- (b) 전사:

```latex
\mu_{t,h}=\widehat\mu^{\mathrm{base}}_{t,h}+\lambda_h\Delta\mu^{\mathrm{TCHIN}}_{t,h}
```

- 전사 확신: 높음
- 명세 대응: 명세 §7 본문 "**Hybrid:** μ=μ_base+λ_h Δμ_TCHIN."(LaTeX 수식 블록 아님, 첨자 t,h와 hat 없음).

## p.8 — 동일 날짜의 종목 간 의존성 및 장기 레이블의 중첩 때문에 IID bootstrap을 사용하지 않고 날짜 블록 재표집, HAC 및 민감도 분석을 적용한다.
- 식 이름: R²_OOS 수식
- 관련 요구사항: PAPER-§7.2-05, SPEC-§8.1-09
- (b) 전사:

```latex
R^2_{\mathrm{OOS},h}=1-\frac{\sum_t\left(y_{t,h}-\widehat y_{t,h}\right)^2}{\sum_t\left(y_{t,h}-\widehat y^{\mathrm{base}}_{t,h}\right)^2}
```

- 전사 확신: 높음
- 명세 대응: 명세에는 이 수식이 없다. 명세 §8.1은 "역사 평균 대비 OOS R²"를 primary 예시로 든다(SPEC-§8.1-09). 논문 식의 분모 기준은 `\widehat y^{\mathrm{base}}_{t,h}`로 표기되어 있다.

## p.9 — 투자 수익을 보장하거나 실제 높은 R²를 전제하지 않는다. (p.8 마지막 문장, p.9 §8.1 제목 바로 아래 "공통 시장 요인, 자기상관, …" 앞)
- 식 이름: 합성 DGP 수식
- 관련 요구사항: PAPER-§8.1-01, SPEC-§8.3-02
- (b) 전사:

```latex
y_{t,h}^*=\beta_h^\top z_t+\sum_r a_{r,h}(R_t)u_{j,t-\ell_r}u_{k,t-m_r}+\delta_h\prod_{j\in S}v_{j,t-\ell_j}+\varepsilon_{t,h}
```

- 전사 확신: 높음
- 명세 대응: 명세 §8.3의 식과 같은 형태. 표기 차이: 논문 이미지의 ε 글꼴을 `\varepsilon`으로 전사했고(φ_m, A_{m,h} 수식 항목과 같은 처리), 명세는 `\epsilon`으로 쓴다. 명세 원문:

```latex
y_{t,h}^*=\beta_h^\top z_t+\sum_r a_{r,h}(R_t)u_{j,t-\ell_r}u_{k,t-m_r}
+\delta_h\prod_{j\in S}v_{j,t-\ell_j}+\epsilon_{t,h}.
```
