# T-CHIN 예측·자동매매 프로젝트 지침 체계 설계

작성일: 2026-12-19 · 상태: 설계 (사용자 승인 대기)

## 1. 의도

사용자는 T-CHIN v2(`docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md`)를 구현해 삼성전자 등
종목의 다중 시계(다음날 종가, 약 3개월·6개월 추세) 주가를 예측하고, 그 예측을 **실제 투자**에 쓰려 한다.

최종 흐름:

```
매일 데이터 갱신 → T-CHIN 예측 → 매수/매도 의견 생성 → 웹사이트 표시
      → (검증 기간) 백테스트로 가상 수익률 시뮬레이션
      → (승인 후) 증권사 API로 한도 안에서 자동 매매
```

설명변수는 ① 동종 종목(SK하이닉스, NVDA 등) ② 관련 ETF(SOXX, SMH, SOXL) ③ 거시지표(환율, VIX,
공포탐욕지수 등) ④ 원자재(유가, 금 등)이며, 입력은 한 행이 아니라 L일×변수 행렬이다. 변수 간
시간에 따른 상호작용을 학습하는 것이 핵심이다.

이번 작업의 산출물은 **모델 코드가 아니라**, 이 프로젝트를 Claude Code와 함께 만들어 가기 위한
지침 체계(CLAUDE.md 계층, skills, hooks, subagents)다. 실제 돈이 걸리므로, 지침의 가장 중요한 역할은
(a) T-CHIN 명세의 검증 규칙을 매 작업에서 지키게 하고 (b) 검증되지 않은 모델이 실계좌 주문으로
이어지는 길을 구조적으로 막는 것이다.

## 2. 목표 · 비목표 · 반목표

**목표**
- 연구 → 백테스트 → 모의투자 → 실계좌로 이어지는 **단계 관문**을 정의하고, 각 관문의 통과 조건을
  Claude가 임의로 바꿀 수 없게 한다.
- T-CHIN 명세의 핵심 규칙(point-in-time 데이터, 누수 방지, 시간순 분할, baseline 대비 우위 검증,
  확증 구간 잠금)을 작업 절차와 자동 검사에 심는다.
- 반복 작업(실험, 데이터 소스 추가, 백테스트, 모델 승격, 일일 운영 점검)의 절차를 skill로 고정한다.
- 독립 검토(누수, 실험, 백테스트, 매매 안전)를 subagent로 분리한다.
- 비밀정보(.env, DB URL, API 키) 유출을 hook으로 차단한다.

**비목표 (이번 작업에서 하지 않음)**
- T-CHIN 모델, 백테스트 엔진, 주문 모듈, 웹 화면의 **구현**. 지침이 생긴 뒤 별도 계획으로 진행한다.
- 승격 기준·위험 한도의 **수치 확정**. 사용자가 정한다(§9).

**반목표 (이렇게 되면 기술적으로 동작해도 실패)**
- Claude가 hook·한도·승격 기준 파일을 스스로 수정해 관문을 우회할 수 있는 구조.
- 실계좌 주문이 "설정 한 줄"이나 "실수 한 번"으로 활성화되는 구조.
- 지침이 너무 길어 매 대화의 맥락을 잠식하고, 정작 중요한 규칙이 묻히는 구조.
- 백테스트 성과만 보고 모델을 채택하는 흐름 (예측 성능 검증과 거래 성과는 별개, 명세 §8.1).

## 3. 제약

- **경로:** 프로젝트가 OneDrive 아래 한글 경로에 있다. Python `.pth`가 cp949로 깨지므로 editable 설치
  금지(`uv sync --no-install-project`). hook 스크립트는 `PYTHONUTF8=1`로 실행하고 경로를 하드코딩하지
  않는다(`$CLAUDE_PROJECT_DIR` 사용).
- **실행 환경:** Windows 11 로컬(RTX 4070 Ti 12GB, 학습용) + GitHub Actions(ubuntu, GPU 없음, 일일 배치)
  + Vercel(Next.js 웹) + Supabase Postgres(운영 DB). hook은 Windows Git Bash와 Linux 모두에서 동작해야 한다.
- **증권사:** 한국투자증권(KIS) Open API. 실전 `openapi.koreainvestment.com:9443`, 모의
  `openapivts.koreainvestment.com:29443`. **현재 코드의 기본값이 실전 도메인**이므로 주문 기능 도입 시
  반드시 분리한다.
- **기존 구조:** 패키지는 `apps/ config/ services/ pipelines/ evals/`, 데이터 레이크는
  `services/data_gateway/market_data_lake/`, 웹은 `app/`(Next.js). 기존 CLAUDE.md의 "매수·매도 단정 금지,
  자동매매 없음" 원칙은 새 목표와 충돌하므로 개정한다.
- **Claude Code 형식:** skills는 `.claude/skills/<이름>/SKILL.md`, subagent는 `.claude/agents/<이름>.md`,
  hooks는 `.claude/settings.json`의 `hooks` 항목 + `.claude/hooks/` 스크립트.

## 4. 접근법 (검토한 세 가지)

| | 방식 | 장점 | 단점 |
|---|---|---|---|
| 1 | CLAUDE.md 한 파일에 전부 | 단순 | 비대해져 맥락 낭비, 규칙이 글로만 존재해 강제력 없음 |
| **2** | **역할별 계층: 루트 CLAUDE.md(짧게) + 폴더별 CLAUDE.md + skills + hooks + subagents** | 필요한 규칙만 필요한 곳에서 로드, 핵심 규칙은 hook으로 강제 | 초기 작성량이 많음 |
| 3 | CLAUDE.md + hooks만 먼저 | 빠른 시작 | 실험·백테스트 절차가 대화마다 달라짐 |

**선택: 2번** (사용자 결정). 실제 돈이 걸린 자동매매이므로 중요한 규칙은 hook으로 강제해야 하고,
T-CHIN 검증 절차는 단계가 많아 skill로 고정할 가치가 크다.

**자동매매 방식:** B — **한도 안에서 자동** (사용자 결정). 일일 손실 한도·종목별 비중 상한·긴급 정지
스위치 안에서는 자동 주문하고, 한도를 넘으면 정지 후 알린다. 반드시 모의투자 기간을 거친 뒤 실계좌로
간다.

## 5. 단계 관문 (Stage Gates)

프로젝트 전체가 따르는 단계. 현재 단계는 `config/stage.yaml`에 기록되고, **단계 상향은 사용자만** 한다.

| 단계 | 이름 | 하는 일 | 다음 단계로 가는 조건 |
|---|---|---|---|
| S0 | 연구 | 데이터 보강, baseline(P0), T-CHIN P1~P7 실험 | 확증 구간(P)에서 사전 고정 baseline 대비 horizon별 우위 + CI (명세 §9 수용 기준) |
| S1 | 백테스트 | 예측 → 매매 규칙 → 비용·슬리피지 포함 시뮬레이션 | `config/promotion_criteria.yaml`의 백테스트 기준 충족 + backtest-validator 검토 통과 |
| S2 | 모의투자 | KIS 모의 계좌로 실제 일일 운영 | 사전 정한 기간 동안 모의 성과·운영 안정성 기준 충족 |
| S3 | 실계좌 소액 | 실계좌, 축소된 한도 | 사전 정한 기간·손실 한도 내 운영 |
| S4 | 실계좌 운영 | 정식 한도 | — (상시 모니터링, 이상 시 S2로 강등) |

- 승격 기준 수치는 **해당 단계 시험 시작 전에** 사용자가 `config/promotion_criteria.yaml`에 고정한다
  (명세 §5·§9: "확증 test 전 결정, 수치 임의 확정 금지"). 시험 후 기준을 바꾸면 그 시험은 무효.
- 어떤 단계든 이상 징후(데이터 결측, drift, 한도 초과, 예측 실패)가 있으면 baseline fallback 또는 매매
  정지가 기본 동작이다.

## 6. 목표 디렉터리 구조 (지침이 전제하는 배치)

이번 작업에서 만드는 것은 ★, 나머지는 이후 구현 단계에서 생길 위치(지침이 이 위치를 기준으로 작성됨).

```
CLAUDE.md                         ★ 개정 (루트, 짧게)
README.md                         ★ 개정 (프로젝트 소개의 "자동매매 없음" 문구 수정)
config/
  stage.yaml                      ★ 현재 단계 (S0)
  promotion_criteria.yaml         ★ 승격 기준 틀 (수치는 사용자 입력, 빈칸/TODO)
  risk_limits.yaml                ★ 위험 한도 틀 (수치는 사용자 입력)
docs/
  research/tchin_v2/              ★ T-CHIN 명세·논문 PDF (프로젝트 루트에서 이동)
  superpowers/specs/              이 문서
src/tchin/                        T-CHIN 패키지 (명세 §9 SPEC-§9-01 모듈 구성 그대로)
  CLAUDE.md                       ★
  data/ model/ train/ xai/ evaluation/ serving/
configs/                          실험 config (SPEC-§9-01: baseline, pure, lite, panel, hybrid .yaml)
tests/test_*.py                   T-CHIN 테스트 (SPEC-§9-01: test_leakage, test_basis, test_ledger,
                                  test_gradients, test_parity)
trading/                          매매 계층
  CLAUDE.md                       ★
  signals/   (예측 → 매수/매도 의견)
  backtest/  (시뮬레이션)
  risk/      (한도·킬스위치)
  broker/    (KIS 어댑터: paper / live 분리)
app/
  CLAUDE.md                       ★ (웹: 예측·의견·백테스트·운영 상태 표시)
experiments/<run_id>/             실험 결과 manifest (원문이 위치를 정하지 않음: 프로젝트 설계,
                                  대용량 산출물 artifacts/는 git 제외)
.claude/
  settings.json                   ★ hooks 등록
  hooks/                          ★ hook 스크립트
  skills/                         ★ 5개
  agents/                         ★ 4개
```

**2026-12-19 사용자 결정: 원문 SPEC-§9-01 배치(src/tchin/, configs/, tests/)를 따름.** 처음 설계는 최상위
`tchin/`과 `experiments/`(config 포함)였으나 사용자가 원문 배치를 택했다. 실험 config는 `configs/`, T-CHIN
테스트는 `tests/` 바로 아래(`tests/test_leakage.py` 등)에 둔다. 원문이 정하지 않은 실험 결과 manifest·산출물만
프로젝트 설계로 `experiments/<run_id>/`에 둔다. 백테스트는 둘 다 둔다: `src/tchin/evaluation/backtest.py`(원문
모듈, 모형 연구용 평가)와 `trading/backtest/`(단계 S1 매매 규칙 시뮬레이션, 프로젝트 설계).
`ML_models/`의 기존 AGBM 실험은 그대로 둔다(이력 보존).

## 7. 지침 구성요소

### 7.1 루트 `CLAUDE.md` (목표 150줄 이내)

담을 것:
1. **프로젝트 한 줄 정의**와 최종 흐름 다이어그램(§1).
2. **현재 단계 확인법**: `config/stage.yaml`. 작업 전 단계 확인, 단계에 맞지 않는 작업(예: S0에서 주문 코드
   작성)은 사용자에게 먼저 확인.
3. **절대 원칙 (요약, 세부는 폴더별 CLAUDE.md)**
   - 미래 정보 누수 금지: 모든 피처는 `available_at ≤ cutoff`. 한국·미국 날짜 직접 조인 금지.
   - 확증 구간(P)은 잠금. 하이퍼파라미터·피처·후보 선택에 사용 금지.
   - baseline보다 낫지 않으면 채택하지 않는다. 단순 baseline 채택도 정당한 결과.
   - 수치 계산은 코드가 한다. LLM이 수익률·지표를 추정하지 않는다(기존 원칙 유지).
   - 실계좌 주문 경로, 위험 한도, 승격 기준, 단계 파일은 **Claude가 수정하지 않는다** — hook으로 강제됨.
   - 비밀정보는 `.env`/GitHub Secrets에만. 코드·노트북·문서에 하드코딩 금지.
4. **매매 의견 표현 원칙 (기존 원칙 개정):** 의견은 모델 출력(예측 분포, 상승확률, 분위수)과 사전 정의
   규칙에서 기계적으로 도출하고, 근거·기준일·불확실성·리스크를 함께 표시한다. LLM이 임의로 "사라/팔아라"를
   만들지 않는다. 의견에는 항상 모델 버전과 예측 시점을 붙인다.
5. **환경 설정** (기존 한글 경로 주의사항 유지 + `uv sync --all-extras --no-install-project`).
6. **명령어 모음**: 테스트, 일일 파이프라인, 실험 실행, 백테스트 (구현되면 채움; 처음엔 존재하는 것만).
7. **어디에 무엇이 있나**: 폴더별 CLAUDE.md, skills, agents 목록과 각 한 줄 설명.
8. 기존 리포트 12섹션 규칙 등 리서치 리포트 관련 내용은 `apps/`(또는 `services/report_service/`)
   하위 CLAUDE.md로 이동해 루트를 가볍게 한다.

### 7.2 `src/tchin/CLAUDE.md` (모델)

- 명세 문서 위치와 "명세가 우선"이라는 원칙. 명세와 다르게 구현할 때는 이유를 실험 manifest에 기록.
- 데이터 계약: 입력 텐서 `B×L×d` + mask + age, 타깃 `y = log(P_{t+h}/P_t)`, h ∈ {1,5,20,60,120}.
  가격 정의(수정주가/명목) 명시.
- point-in-time 규칙 목록(명세 §1.2)을 체크리스트로.
- 분할 규칙: 시간순 expanding/rolling, horizon별 purge/mask, 스케일러·기저 중심화는 학습 fold에서만 적합.
- 실험 단계 P0~P7 표와 "matched 비교"(동일 데이터·fold·seed·지표) 원칙.
- 출력 규칙: Student-t μ는 로그수익률 중앙값. 가격은 `P_t·exp(μ)` 중앙값으로 표시, "기대 종가"라고
  부르지 않는다. 상승확률 `1−F_ν(−μ/σ)`.
- 재현성: 모든 실험은 config + 코드 해시 + 데이터 스냅샷 + seed를 manifest로 남긴다.
- 테스트 필수: `test_leakage`, `test_basis`, `test_ledger`, `test_gradients`, `test_parity` (명세 §9).
- GPU 12GB 기준 batch·profiling 메모.

### 7.3 `trading/CLAUDE.md` (매매)

- **paper / live 이중 구조:** `trading/broker/`는 동일 인터페이스의 `PaperBroker`(KIS 모의 도메인)와
  `LiveBroker`(실전 도메인)로 분리. 실전 도메인 문자열은 `LiveBroker` 한 곳에만 존재.
- **실계좌 주문이 나가려면 세 조건 모두 필요(코드로 강제):**
  1. `config/stage.yaml`의 단계가 S3 이상
  2. 환경변수 `TRADING_MODE=live` (기본값 paper)
  3. 킬스위치 해제 상태 (DB 플래그 + 로컬 파일 둘 중 하나라도 정지면 정지)
- 위험 한도는 `config/risk_limits.yaml`에서만 읽는다: 일일 최대 손실, 종목별 최대 비중, 1회 주문 최대 금액,
  일일 최대 주문 횟수, 허용 종목 목록. 한도 초과 시 주문 거부 + 매매 정지 + 알림.
- 주문 전 사전검사(pre-trade check)와 주문 후 기록(주문·체결·사유·모델 버전)을 DB에 남긴다.
- 백테스트 규칙: 체결 시점(신호 다음 거래일 시가 등) 명시, 수수료·세금·슬리피지 포함, turnover·MDD·
  시장 노출 보고, 예측 성능과 거래 성과를 분리 평가, 백테스트 기간은 모델 학습에 쓰지 않은 구간만.
- 테스트에서는 실제 주문 API를 절대 호출하지 않는다(모킹).
- 백테스트 라이브러리: **내 판단 — vectorbt를 1순위 후보**로 두되(벡터화, 다종목, 비용 모델 지원),
  구현 계획 단계에서 backtesting.py·자체 구현과 비교해 확정. 지침에는 라이브러리와 무관한 규칙만 쓴다.

### 7.4 `app/CLAUDE.md` (웹)

- 표시 항목: 종목별 예측(중앙값, 분위수 구간, 상승확률, horizon별), 매수/매도 의견과 근거, 모델 버전·
  예측 시점·데이터 기준일, 백테스트 결과, 현재 단계·킬스위치 상태·최근 주문.
- 웹은 **읽기 전용 + 킬스위치 켜기만** 허용(B 방식). 주문 실행·한도 변경·단계 변경 UI는 만들지 않는다.
- DB 접근은 서버 측 API route에서만, 비밀값은 Vercel 환경변수.
- 문구 원칙: "예측", "모델 의견"으로 표기, 확정적 표현 금지, 불확실성 함께 표시.

### 7.5 Skills (`.claude/skills/`)

각 SKILL.md는 "언제 쓰는가"(description) + 절차 체크리스트 + 완료 조건으로 구성.

| 이름 | 언제 | 핵심 절차 |
|---|---|---|
| `run-experiment` | 새 모델/baseline/설정 실험 | P단계 확인 → config 작성 → 누수 테스트 → 학습 → OOS 평가(horizon별 R²·NLL·CRPS·coverage) → manifest 저장 → experiment-reviewer 호출 → 결과 요약 |
| `add-data-source` | 새 설명변수·데이터 소스 추가 | 출처·라이선스·이용 가능 시각 조사 → `available_at` 정의 → provider 작성(기존 `market_data_lake` 패턴) → asset registry 등록 → feature manifest 갱신 → 품질검사·누수 테스트 → leakage-auditor 호출 |
| `run-backtest` | 예측을 매매 규칙으로 시뮬레이션 | 사용 모델·기간이 학습 구간과 겹치지 않는지 확인 → 비용·슬리피지·체결 규칙 명시 → 실행 → 성과(수익률, MDD, Sharpe, turnover, 벤치마크 대비) → backtest-validator 호출 |
| `promote-model` | 모델 교체 또는 단계 상향 심사 | `promotion_criteria.yaml` 기준과 결과 대조표 작성 → 검토 agent 결과 첨부 → **사용자에게 승인 요청만** 하고 파일은 수정하지 않음 |
| `daily-ops-check` | 일일 운영 상태 점검 | 파이프라인 실행 결과, 데이터 결측·지연, 예측 생성 여부, drift, 실현 레이블 도착분 성과, 주문·한도 상태 확인 → 이상 시 정지/fallback 권고 |

### 7.6 Hooks (`.claude/settings.json` + `.claude/hooks/*.py`)

모든 hook은 Python 표준 라이브러리만 사용(가상환경 없이도 동작), `PYTHONUTF8=1`, 프로젝트 루트는
`$CLAUDE_PROJECT_DIR`. 차단 시 이유를 한국어로 출력해 Claude와 사용자가 알 수 있게 한다.

| hook | 시점 · 대상 | 동작 |
|---|---|---|
| `guard_protected_files.py` | PreToolUse · Edit/Write/NotebookEdit | 두 등급으로 보호. **deny(항상 차단)**: `config/stage.yaml`, `config/risk_limits.yaml`, `config/promotion_criteria.yaml`, `.claude/settings.json`, `.claude/hooks/**` — 메시지 "사용자가 직접 수정해야 하는 파일". **ask(매번 사용자 확인)**: `trading/broker/live*.py`, `trading/risk/**` — 코드는 Claude가 작성할 수 있어야 하므로 수정마다 hook이 `permissionDecision: "ask"`로 사용자 확인 창을 띄운다(자동 모드에서도) |
| `guard_secrets.py` | PreToolUse · Read/Grep/Bash/Edit/Write | `.env`, `.env.*`(예시 파일 제외) 읽기 차단. 편집 내용에 비밀 패턴(Postgres URL에 비밀번호, `sk-ant-`, KIS 키 형태 등) 포함 시 차단 |
| `guard_bash.py` | PreToolUse · Bash | ① `git commit` 전 staged diff 비밀 패턴 검사 ② 실전 도메인(`openapi.koreainvestment.com`) 직접 호출, `TRADING_MODE=live` 설정 명령 차단 ③ 보호 파일을 셸로 수정하는 명령(sed/echo/rm 등) 차단 ④ `git push --force`·`--no-verify` 차단 |
| `run_leakage_tests.py` | PostToolUse · Edit/Write (`src/tchin/data/**`, `services/data_gateway/**`, 피처 관련 경로) | 누수·데이터 계약 테스트를 빠르게 실행, 실패 시 결과를 Claude에게 피드백 |
| `session_context.py` | SessionStart | 현재 단계, 킬스위치 상태, 마지막 파이프라인 실행 결과 한 줄 요약을 맥락에 주입 |

**한계 명시:** hook은 Claude의 실수를 막는 장치이지 보안 경계가 아니다. 사람이 직접 하는 수정이나 다른
도구의 수정은 막지 않는다. 실계좌 보호의 본체는 §7.3의 런타임 3중 조건(코드)이고, hook은 그 코드를
Claude가 약화시키지 못하게 하는 보조층이다. `.claude/settings.json`과 hook 자체도 보호 목록에 넣어
Claude가 스스로 해제하지 못하게 한다.

### 7.7 Subagents (`.claude/agents/`)

모두 **읽기 전용 도구**(Read, Grep, Glob, 테스트 실행용 Bash)만 갖고, 결과는 "통과/조건부/실패 + 근거
파일:줄" 형식으로 보고한다.

| 이름 | 역할 | 주로 보는 것 |
|---|---|---|
| `leakage-auditor` | 미래 정보 누수 감사 | as-of join, 한·미 날짜 정렬, forward-fill, 스케일러 적합 범위, 레이블 만기, fold 격리 |
| `experiment-reviewer` | 실험 결과 검토 | matched 비교 여부, 확증 구간 오염, baseline 강도, 통계적 불확실성(block bootstrap/CI), 과적합 신호 |
| `backtest-validator` | 백테스트 신뢰성 검증 | 체결 가정, 비용 반영, 생존자 편향, 학습 구간 중복, 지나치게 좋은 결과의 원인 |
| `trading-safety-reviewer` | 매매 코드 안전 검토 | 3중 조건 유지, 한도 우회 경로, 실전 도메인 노출, 예외 시 기본 동작(정지), 테스트의 실 API 호출 여부 |

### 7.8 기타 변경

- 프로젝트 루트의 명세 md·논문 PDF를 `docs/research/tchin_v2/`로 이동.
- `README.md`: "자동매매·주문 API·매수매도 추천 기능은 없습니다" → 단계 관문 기반 예측·자동매매 프로젝트로
  소개 갱신.
- `.gitignore`: `experiments/**/artifacts/`, 모델 체크포인트(`*.pt`, `*.ckpt`), 킬스위치 로컬 파일 추가.
- `tests/hooks/`에 hook 스크립트 단위 테스트(입력 JSON → 허용/확인/차단) 작성.

### 7.9 설계 검토에서 정한 사항 (내 판단, 사용자 확인 가능)

- **보호 등급 분리:** 설정·단계·hook 파일은 항상 차단, 위험관리·실전 주문 코드는 수정마다 사용자 확인(§7.6).
  모두 차단하면 Claude가 해당 코드를 구현할 수 없기 때문.
- **작성 순서:** 이번 작업에서는 `config/*.yaml`, hook 스크립트를 먼저 만들고 `.claude/settings.json`
  등록을 **마지막**에 한다. 등록 후에는 보호 대상이 되어 Claude가 수정할 수 없다.
- **웹 인증:** 웹은 계좌·포지션·킬스위치를 다루므로 **로그인 필수**. 비로그인 공개 페이지는 두지 않는다.
- **기존 리포트 규칙 이동:** 기존 CLAUDE.md의 리서치 리포트 12섹션 규칙·에이전트 행동 원칙은
  `services/report_service/CLAUDE.md`로 옮긴다. 기존 리포트 기능은 유지한다.
- **존재하지 않는 테스트:** `run_leakage_tests.py`는 대상 테스트 파일이 아직 없으면 조용히 통과한다.
- **subagent의 Bash:** 테스트·조회 명령 실행용으로만 허용하고, 각 agent 지침에 "파일 수정·git 쓰기 금지"를 명시.
- **hook 테스트:** `tests/hooks/`의 hook 단위 테스트는 이번 작업에 포함한다(hook이 실제로 막는지 검증).

### 7.10 원문 기준 원칙 (사용자 지시, 2026-12-19 추가)

사용자 지시: **논문·명세의 내용을 임의로 생략·단순화·변경하지 않는다.** 따라서 §7.2의 "방법론 요약"
방식을 폐기하고 다음으로 대체한다.

- **원문 보존:** `docs/research/tchin_v2/`에 명세 md, 논문 PDF, 논문 전체 텍스트 추출본(txt), PDF에 이미지로
  삽입된 수식의 목록·전사(수식 md).
- **요구사항 추적표 `REQUIREMENTS.md`:** 명세와 논문의 모든 규범적 문장을 ID(`SPEC-§x.y-NN`,
  `PAPER-§x.y-NN`)와 함께 **원문 그대로** 인용. 두 문서가 다른 부분(예: P0 baseline 목록, 논문 §7.2의
  Directional Accuracy/MCC·PIT 지표)은 합집합. 모순은 임의 선택하지 않고 사용자에게 묻는다.
- **변경 기록 `DEVIATIONS.md`:** 원문과 다르게 구현하는 유일한 경로. 사용자 승인 일자 없는 항목은 무효.
- **지침 작성 규칙:** 방법론 규칙은 ID + 원문 인용으로만 쓴다. 인용이 원문에 실제로 있는지 테스트로 검사.
- **subagent 추가:** `spec-fidelity-reviewer`(읽기 전용) — 구현·실험·지침의 원문 충실도 검사.
  `run-experiment`, `promote-model` skill이 호출. subagent는 총 5개.

## 8. 빌더에게 맡기는 것

- 각 파일의 정확한 문구와 분량(위 목표 분량 내).
- hook 비밀 패턴 정규식 세부, 보호 경로 glob 세부(위 목록 기준).
- skill 체크리스트의 세부 문항.
- `config/*.yaml`의 키 이름과 구조(값은 비워 두고 주석으로 의미 설명).

## 9. 사용자 결정 사항

- **승격 기준 수치** (OOS 우위의 기준 지표·CI 수준, 백테스트 최소 Sharpe/최대 MDD, 모의투자 기간):
  각 단계 시험 시작 전 `config/promotion_criteria.yaml`에 사용자가 입력. 지침 작성 시점에는 빈칸 + 설명.
- **위험 한도 수치** (일일 손실 한도, 종목 비중 상한, 주문 금액 상한, S3 소액 규모):
  S2 시작 전 `config/risk_limits.yaml`에 사용자가 입력.
- **알림 채널** (한도 초과·정지 알림을 어디로 받을지): S2 전까지 결정.
