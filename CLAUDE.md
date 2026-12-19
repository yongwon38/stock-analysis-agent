# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트

T-CHIN v2 기반 다중 시계 주가 예측을 실제 투자에 쓰기 위한 단계별 예측·백테스트·자동매매 프로젝트
(사용자가 정한 프로젝트 목적. 사용자 예: 삼성전자 다음날 종가와 약 3개월·6개월 추세, 입력은 동종 종목·관련
ETF·거시지표·원자재의 L일×변수 행렬).
모델의 horizon 집합과 입력 변수 그룹은 원문이 정하며 위 예로 줄이지 않는다: horizon은 SPEC-§1-02,
PAPER-§2.1-01, 입력 그룹은 SPEC-§1.1-01 ~ SPEC-§1.1-07, PAPER-§2.1-08 ~ PAPER-§2.1-11 (REQUIREMENTS.md 인용).
- **SPEC-§1-02**
> 대상 자산 a(초기 삼성전자, 후속 다종목), 거래일 t, lookback L, 변수 그룹 수 p, forecast horizon h∈H={1,5,20,60,120}를 정의한다. 60·120거래일은 약 3·6개월의 근사다.

```
매일 데이터 갱신 → T-CHIN 예측 → 매수/매도 의견 생성 → 웹사이트 표시
      → (검증 기간) 백테스트로 가상 수익률 시뮬레이션
      → (승인 후) 증권사 API로 한도 안에서 자동 매매
```

기존 리서치 리포트 기능은 유지된다 (`services/report_service/CLAUDE.md`).

## 현재 단계

현재 단계는 `config/stage.yaml`에 있다. 작업 전에 확인하고, **단계 상향은 사용자만** 한다.
단계에 맞지 않는 작업(예: S0에서 주문 코드 작성)은 먼저 사용자에게 확인한다.

| 단계 | 이름 | 하는 일 |
|---|---|---|
| S0 | 연구 | 데이터 보강, baseline(P0), T-CHIN P1~P7 실험 |
| S1 | 백테스트 | 예측 → 매매 규칙 → 비용·슬리피지 포함 시뮬레이션 |
| S2 | 모의투자 | KIS 모의 계좌로 실제 일일 운영 |
| S3 | 실계좌 소액 | 실계좌, 축소된 한도 |
| S4 | 실계좌 운영 | 정식 한도 (이상 시 S2로 강등) |

승격 기준 수치는 시험 시작 전에 사용자가 `config/promotion_criteria.yaml`에 고정한다.
이상 징후(데이터 결측, drift, 한도 초과, 예측 실패) 시 검증된 baseline fallback 또는 매매 정지가 기본 동작이다
(매매 정지는 프로젝트 운영 규칙. 모니터링·fallback의 원문은 SPEC-§9-10, PAPER-§8.2-04, SPEC-§9-11 그대로).
- **SPEC-§9-10**
> 운영: daily batch inference, 데이터 지연·missing/stale rate·drift·실현 레이블 도착 후 calibration/GPU runtime 모니터링; failure 시 검증된 baseline fallback.

## 절대 원칙

세부는 폴더별 CLAUDE.md를 따른다. 원칙 1~3은 아래 ID의 원문을 그대로 적용한다(요약이 아니다). 인용된 ID에
`출처 차이:` 상대 ID가 있으면 그 상대 ID도 합집합으로 적용한다.

1. 미래 정보 누수 금지 — SPEC-§1.2-02, SPEC-§1.2-03, PAPER-§2.2-02 원문 그대로 적용
> 예측 cutoff τ 이하에서만 as-of join.
> 한국과 미국의 날짜를 그대로 조인하지 않는다. 동일 날짜 미국 장 마감 정보는 한국 장 마감 시점에 미래일 수 있다.
> 날짜 기준 단순 병합 대신 available_at ≤ cutoff인 자료를 사용한다.

   상대 ID(합집합 적용): PAPER-§2.2-01, SPEC-§9-05, PAPER-§8.2-05, SPEC-§9-09, PAPER-§6.1-07
2. 확증 구간(P) 잠금 — SPEC-§8.1-04, SPEC-§4.1-06, PAPER-§7.2-02 원문 그대로 적용
> 하이퍼파라미터·데이터 선택 후 P 잠금.
> 미래 확증 구간으로 후보 선택 금지.
> Expanding/rolling dev 창에서 후보를 선택한 뒤 확증 기간을 잠근다.

   상대 ID(합집합 적용): SPEC-§8.1-01, PAPER-§5.1-06, SPEC-§4.1-02
3. baseline 채택 기준 — SPEC-§9-07, SPEC-§7-14, PAPER-§7.1-06, PAPER-§초록-17 원문 그대로 적용
> 성능 우위: 사전 정의 baseline 대비 독립 P에서 horizon별 개선 및 CI; 없으면 채택 보류.
> 단순 baseline이 더 좋으면 baseline을 채택하는 것도 정당한 결과.
> 강한 baseline이 우수하면 해당 모델을 채택하는 것도 연구 결과다.
> 예측 성능
> 독립 미래 기간의 성능을 우선하며 단순 기준 모형의 승리도 허용

   상대 ID(합집합 적용): PAPER-§7.2-07, SPEC-§0-03, SPEC-§5-20, SPEC-§9-08, SPEC-§5-19, PAPER-§5.3-04
4. 수치 계산은 코드가 한다. LLM이 수익률·지표를 추정하지 않는다.
5. 실계좌 주문 경로, 위험 한도, 승격 기준, 단계 파일은 Claude가 수정하지 않는다 (hook으로 강제).
6. 비밀정보는 `.env`/GitHub Secrets에만. 코드·노트북·문서에 하드코딩 금지.
7. T-CHIN 논문·명세 내용을 임의로 생략·단순화·변경하지 않는다. 기준은 `docs/research/tchin_v2/` 원문과
   `REQUIREMENTS.md`, 변경은 `DEVIATIONS.md` 기록 + 사용자 승인으로만 한다. 방법론 지침은 요구사항 ID와
   원문 인용으로만 쓴다 (이 파일에 방법론을 요약하지 않는다).

## 매매 의견 원칙

의견은 모델 출력(예측 분포, 상승확률, 분위수)과 사전 정의 규칙에서 기계적으로 도출하고, 근거·기준일·
불확실성·리스크를 함께 표시한다. LLM이 임의로 "사라/팔아라"를 만들지 않는다. 의견에는 항상 모델 버전과
예측 시점을 붙인다. 실계좌 주문은 단계(S3 이상)·`TRADING_MODE`·킬스위치 3중 조건이 모두 충족될 때만 가능하다.

## 환경 설정

**Important — Windows Korean-path workaround**: `pip install -e .` creates a `.pth` file in
site-packages that contains the project path. Because this project lives under a Korean-character
directory, Python's `cp949` codec cannot read it back, crashing the site module. Do NOT run
`pip install -e .` for this project.

The same applies to `uv`: plain `uv sync` / `uv run` install the project in editable mode and
write the same `.pth` file. Locally use `uv sync --all-extras --no-install-project`, then run
`.\.venv\Scripts\python.exe` directly. If `.venv/Lib/site-packages/_editable_impl_stock_analysis_agent.pth`
appears, delete it. Set `PYTHONPATH` before any python/pytest command (run from the repo root):

```powershell
$env:PYTHONPATH = (Get-Location).Path
```

NumPy note: if pandas ImportError appears with NumPy 2.x, run `pip install "numpy<2" --upgrade`.
환경 변수는 `.env`(`.env.example` 참고). 파일은 UTF-8로 쓴다.

## 명령어

```powershell
# 단위 테스트 / hook 테스트 (PYTHONPATH 설정 후)
PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/unit -q -p no:cacheprovider
PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/hooks -q -p no:cacheprovider

# 리서치 리포트 CLI
python -m apps.cli.main AAPL --market US
python -m apps.cli.main 005930 --market KR

# 일일 시장 데이터 파이프라인
python -m pipelines.run_daily_wide_market_data --days 7
```

실험·백테스트 명령은 구현되면 추가한다.

## 지침 지도

폴더별 CLAUDE.md (해당 폴더 작업 시 적용):
- `src/tchin/CLAUDE.md` — T-CHIN 모델·데이터·학습 규칙 (`src/tchin/`, `configs/`, `tests/test_*.py`)
- `trading/CLAUDE.md` — 매매 규칙·백테스트·브로커 연동
- `app/CLAUDE.md` — 예측·의견 웹 대시보드
- `services/report_service/CLAUDE.md` — 리서치 리포트 기능 (12섹션 등)

Skills (`.claude/skills/`):
- `run-experiment` — T-CHIN 실험(P0~P7) 실행 절차
- `add-data-source` — 데이터 소스 추가 절차 (available_at 포함)
- `run-backtest` — 백테스트 실행 절차
- `promote-model` — 모델/단계 승격 심사 절차
- `daily-ops-check` — 일일 운영 점검

Subagents (`.claude/agents/`):
- `leakage-auditor` — 미래 정보 누수 검사
- `experiment-reviewer` — 실험 설계·결과 검토
- `backtest-validator` — 백테스트 유효성 검토
- `trading-safety-reviewer` — 주문 경로·한도·킬스위치 검토
- `spec-fidelity-reviewer` — 구현·실험·지침의 논문·명세 원문 충실도 검사 (읽기 전용)

Hooks (`.claude/hooks/`, `.claude/settings.json`):
- `guard_protected_files.py` — 단계·위험한도·승격기준·주문 경로 파일 수정 차단/확인
- `guard_secrets.py` — `.env` 읽기와 코드에 비밀정보 쓰기 차단
- `guard_bash.py` — 실계좌 주문, force push, `.env` 접근, 보호 파일 수정 등 위험한 Bash·PowerShell 명령
  차단 (보호 파일 읽기·git add/diff/log, 커밋 메시지·grep 패턴 속 언급은 허용)
- hook 원칙: 판정이 모호하면 차단 대신 확인(ask)
- `run_leakage_tests.py` — 데이터 코드 수정 후 누수·데이터 계약 테스트 자동 실행
- `session_context.py` — 세션 시작 시 단계·킬스위치 상태·마지막 파이프라인 실행 주입

원문 자료 (`docs/research/tchin_v2/`): 명세 md, 논문 pdf, 논문 txt, 수식 md, `REQUIREMENTS.md`(요구사항 ID와
원문 인용), `DEVIATIONS.md`(승인된 변경 기록).
