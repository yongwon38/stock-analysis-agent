# S0 시점 정렬 데이터셋과 P0 기준 모형 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 삼성전자를 대상으로 미래 정보 누수가 없는 시점 정렬 데이터셋을 만든다. 그 위에서 원문 P0 기준 모형 전부(명세·논문 합집합, ARIMAX와 VAR를 각각 구현해 13종)를 같은 조건으로 학습·평가해 T-CHIN의 기준선 비교표를 만든다.

**Architecture:**
- Supabase `market_data_daily_wide`에서 원천 데이터를 읽고, 누락분은 원천에서 받아 "빈 칸만 채우는" 방식으로 백필한다.
- 컬럼별 `available_at` 규칙으로 KRX 거래일 t의 cutoff 기준 데이터를 만들고, 해시가 붙은 로컬 스냅샷으로 고정한다.
- walk-forward fold(훈련→탐색→확인, purge 포함)와 P 잠금 가드 위에서 기준 모형을 돌린다. 지표는 원문 합집합으로 계산하고, 실행마다 `experiments/<run_id>/`에 manifest를 남긴다.

**Tech Stack:** Python 3.12(.venv), pandas, numpy, pyarrow, scikit-learn, lightgbm, xgboost, statsmodels, arch, torch(CPU), neuralforecast, psycopg, yfinance, pykrx, pytest

**Spec:** `docs/superpowers/specs/2026-12-19-s0-data-and-p0-baselines-design.md`. 방법론 원문은 `docs/research/tchin_v2/REQUIREMENTS.md`다.

## Global Constraints

- 방법론은 REQUIREMENTS.md의 ID와 원문으로만 따른다. 코드와 테스트에는 `# REQ: <ID>` 주석을 단다. 인용 ID에 `출처 차이:` 상대 ID가 있으면 합집합으로 적용한다. 원문과 다르게 해야 하면 구현을 멈추고 보고한다(DEVIATIONS.md와 사용자 승인 필요).
- 확증 구간 P 시작일은 **2024-12-19**다. P에 속한 날짜는 학습, 탐색, 확인, 하이퍼파라미터 결정, 피처 결정 어디에도 쓰지 않는다. 레이블 끝(t+h)이 P에 들어가는 표본도 쓰지 않는다. 이번 계획에서는 P를 평가하지 않는다.
- horizon H = {1, 5, 20, 60, 120}. 타깃은 y_{t,h} = log(P_{t+h}/P_t)이고, 가격 P는 삼성전자 분할 조정·배당 미조정 종가(yfinance `auto_adjust=False`의 Close)다. (SPEC-§1-02, SPEC-§1-03)
- cutoff τ_t는 KRX 거래일 t의 장 마감 직후다(SPEC-§1-01). 행 t에는 `available_at ≤ τ_t`인 값만 들어간다. 한·미 날짜를 직접 조인하지 않는다(SPEC-§1.2-02/03). 무제한 forward-fill은 하지 않는다(SPEC-§1.2-05).
- Supabase 쓰기는 추가만 한다. 새 컬럼을 추가하고, NULL인 칸만 채운다. 기존 값은 절대 덮어쓰지 않는다. 연구는 로컬 스냅샷으로만 한다.
- 수치는 코드가 계산한다. 결과 문서의 숫자는 코드가 만든 산출물에서 그대로 옮긴다.
- 테스트는 네트워크·증권사·DB에 접속하지 않는다(mock 또는 fixture 사용). 실데이터 작업은 운영 task(T3, T10, T12)에서만 한다.
- 비밀정보는 환경변수로만 읽는다(`SUPABASE_DB_URL`). 값을 출력하거나 로그에 남기지 않는다. env 파일을 직접 열지 않는다.
- Windows 한글 경로: `pip install -e .`와 plain `uv sync`/`uv run`은 금지한다. `uv sync --all-extras --no-install-project`를 쓰고, 테스트는 `PYTHONPATH=. .venv/Scripts/python.exe -m pytest ... -q -p no:cacheprovider`로 실행한다. import 경로는 `src.tchin...`이다.
- 커밋은 메시지 파일과 `git commit -F <파일>`로 한다. Bash 명령에 `.env` 문자열을 쓰지 않는다.
- 피처와 모형 목록은 실험 전에 확정하고, 결과를 본 뒤 바꾸지 않는다.

## Review Focus

1. 미국은 거래하고 한국은 휴장인 날, 또는 그 반대인 날: 행은 KRX 거래일에만 생긴다. 행 t에는 τ_t 이전에 끝난 가장 최근 미국 값이 들어가고, age가 기록된다(T4 테스트).
2. 2018-05-04 삼성전자 50:1 액면분할 전후: 분할 조정 종가 기준 로그수익률에 분할 크기의 점프(|log 50|)가 없어야 한다(T5 테스트).
3. 시작이 늦은 시계열(야간선물, 공포탐욕지수): 이전 구간은 값 0과 마스크 1로 채우고, 행을 버리지 않는다(T4, T8 테스트).
4. P 경계 직전의 장기 horizon: t < 2024-12-19라도 t+h가 P에 들어가면 그 표본은 레이블이 없는 것으로 처리한다. 학습·탐색·확인 어디에도 넣지 않는다(T6 테스트).
5. Supabase나 원천 접속이 실패하면: 부분 스냅샷을 만들지 않고 예외로 중단한다(T5 테스트).

---

### Task 1: 연구 의존성, 패키지 골격, 분할 설정

**Files:**
- Modify: `pyproject.toml` (`[project.optional-dependencies]`에 `research` 추가)
- Create: `src/__init__.py`, `src/tchin/__init__.py`, `src/tchin/data/__init__.py`, `src/tchin/train/__init__.py`, `src/tchin/evaluation/__init__.py`, `src/tchin/models/__init__.py`, `src/tchin/models/baselines/__init__.py`
- Create: `configs/splits.yaml`, `src/tchin/config.py`
- Test: `tests/unit/tchin/test_config.py`

**Interfaces:**
- Produces:
  - `load_splits(path: str | Path = "configs/splits.yaml") -> SplitsConfig`
  - `SplitsConfig` (frozen dataclass): `p_start: date`, `horizons: tuple[int, ...]`, `min_train_days: int`, `search_days: int`, `confirm_days: int`, `step_days: int`
  - `H = (1, 5, 20, 60, 120)`

- [ ] **Step 1: 테스트 작성**

```python
def test_splits_lock_values():
    cfg = load_splits()
    assert cfg.p_start == date(2024, 12, 19)
    assert cfg.horizons == (1, 5, 20, 60, 120)

def test_splits_config_is_frozen():
    cfg = load_splits()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.p_start = date(2030, 1, 1)
```

- [ ] **Step 2: 실패 확인.** FAIL(모듈 없음)이 나와야 한다.
- [ ] **Step 3: 구현한다.**
  - `research` extra: `scikit-learn>=1.4`, `lightgbm>=4.3`, `xgboost>=2.0`, `statsmodels>=0.14`, `arch>=7.0`, `pyarrow>=15`, `torch>=2.2`, `neuralforecast>=1.7`
  - torch는 CUDA 빌드로 설치한다. 이 PC의 GPU는 RTX 4070 Ti(12GB)이고 드라이버는 610.88이다.
    - `pyproject.toml`에 `[[tool.uv.index]]`로 PyTorch CUDA 인덱스(예: `https://download.pytorch.org/whl/cu126`, `explicit = true`)를 등록한다.
    - `[tool.uv.sources]`에서 `torch`가 `sys_platform == 'win32'`일 때만 그 인덱스를 쓰도록 marker를 단다. Linux CI는 기본 PyPI의 CPU 빌드를 쓴다.
    - 설치 후 `torch.cuda.is_available()`이 True인지, `torch.cuda.get_device_name(0)`이 "RTX 4070 Ti"를 포함하는지 확인하고 보고서에 남긴다.
  - `uv sync --all-extras --no-install-project`를 실행한다. `.venv/Lib/site-packages/_editable_impl_stock_analysis_agent.pth`가 생기면 지운다.
  - `uv.lock` 갱신은 이 task 커밋에 포함한다.
  - `configs/splits.yaml`에는 다음 값을 넣는다. `# REQ: SPEC-§8.1-01, SPEC-§8.1-04` 주석을 붙인다. 숫자는 시작값이며 실행 전에 고정한다.

```yaml
p_start: 2024-12-19
horizons: [1, 5, 20, 60, 120]
min_train_days: 1500
search_days: 250
confirm_days: 250
step_days: 250
```

- [ ] **Step 4: 통과 확인.** 같은 테스트와 `tests/unit` 전체를 돌려 모두 PASS인지 본다.
- [ ] **Step 5: 커밋한다.** 메시지: `Add research deps, src/tchin skeleton, locked splits config`

---

### Task 2: 카탈로그 보강과 "빈 칸만 채우기" 쓰기 모드

**Files:**
- Modify: `services/data_gateway/market_data_lake/market_data_catalog.py`
- Create: `services/data_gateway/market_data_lake/providers/fred_wide_provider.py`
- Modify: `services/data_gateway/market_data_lake/wide_market_database.py`(SQLite·Postgres upsert에 `fill_nulls_only` 추가)
- Modify: `pipelines/backfill_wide_market_data.py`(`--fill-nulls-only` 플래그와 `fred` provider 선택)
- Modify: `services/data_gateway/market_data_lake/providers/yfinance_wide_provider.py`(open/high/low 필드 지원이 없으면 추가)
- Test: `tests/unit/test_market_data_catalog_s0.py`, `tests/unit/test_wide_fill_nulls.py`, `tests/unit/test_fred_wide_provider.py`

**Interfaces:**
- Produces:
  - 카탈로그 새 컬럼: `kr_005930_open`, `kr_005930_high`, `kr_005930_low`, `us_mu_close`, `us_mu_volume`, `fx_dxy_close`(심볼 `DX-Y.NYB`), `rate_us_2y_fred`(FRED `DGS2`), `rate_us_2y_10y_spread_fred`(파생: `rate_us_10y − rate_us_2y_fred`)
  - `rate_us_2y`의 표시 이름은 "미국 13주 단기채 금리(^IRX)"로 바꾼다. 컬럼 이름은 그대로 둔다.
  - `upsert_points(points, *, fill_nulls_only: bool = False) -> int`. True이면 각 칸을 `COALESCE(기존, 새값)`으로 쓴다.
  - `FredWideProvider.fetch(columns, start: date, end: date) -> list[MarketDataPoint]`. 받는 곳은 `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2`이고 결측 표기 "."는 건너뛴다.

- [ ] **Step 1: 테스트를 작성한다.**
  - `test_new_columns_registered`: 위 8개 컬럼 이름이 `market_data_columns()`에 있다.
  - `test_rate_us_2y_relabelled`: `rate_us_2y`의 `display_name_ko`에 "13주"가 들어 있다.
  - `test_fill_nulls_only_keeps_existing_sqlite`: 임시 SQLite에 (2020-01-02, `kr_005930_close`=100)을 넣는다. 그다음 `fill_nulls_only=True`로 같은 칸에 999를 쓰고, 빈 칸 `us_mu_close`에 50을 쓴다. 결과는 100과 50이어야 한다.
  - `test_default_upsert_unchanged`: `fill_nulls_only=False`이면 999로 덮어써져야 한다. 기존 동작을 보존하는지 보는 테스트다.
  - `test_postgres_fill_nulls_sql`: Postgres 경로가 만드는 SQL 문자열에 `COALESCE(market_data_daily_wide.<col>, EXCLUDED.<col>)`가 들어 있다. 커서는 mock으로 대체한다.
  - `test_fred_parse`: fixture CSV(`DATE,DGS2` 헤더, "." 결측 1행 포함)를 파싱하면 결측 행이 빠지고 값은 float이다. `httpx`는 mock으로 대체한다.
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현한다.**
  - Postgres 경로는 `SET col = COALESCE(market_data_daily_wide.col, EXCLUDED.col)`이고 SQLite 경로도 같은 방식이다.
  - 백필 CLI 기본값은 `fill_nulls_only=False`로 둔다. 기존 동작과 같다.
- [ ] **Step 4: 통과 확인.** 변경한 테스트와 `tests/unit`, `tests/integration`이 PASS여야 한다. 데이터 경로를 수정하면 누수 테스트 hook이 자동으로 돈다.
- [ ] **Step 5: 커밋한다.** 메시지: `Catalog: add S0 columns, FRED DGS2, relabel ^IRX; fill-nulls-only upsert`

---

### Task 3: 백필 실행 (운영 task, 실데이터)

**Files:**
- Create: `scripts/s0_backfill.ps1` (이 task에서 실행한 명령을 그대로 기록)
- Create: `docs/research/s0/backfill_log.md` (실행 결과: 컬럼별 채운 칸 수, 최초일과 최종일)

**Interfaces:**
- Consumes: Task 2의 `--fill-nulls-only`, `fred` provider
- Produces: Supabase 테이블에 새 컬럼이 생기고 NULL 칸이 채워진 상태

- [ ] **Step 1: 실행 전 기록을 남긴다.** 읽기 전용 SELECT로 대상 컬럼별 non-null 개수, 최초일, 최종일을 조회해 로그에 적는다. 접속 문자열은 `SUPABASE_DB_URL` 환경변수에서 읽는다.
- [ ] **Step 2: 아래 범위를 `--fill-nulls-only`로 백필한다.**
  - yfinance:
    - 삼성전자 OHLC와 거래량
    - 하이닉스, 엔비디아, TSMC, ASML, 애플, MU
    - 지수 8종, 환율 5종과 DXY, 원자재 5종, 미국 10·30년 금리
    - 기간: `--start 2000-01-01`부터 오늘까지
  - pykrx: 삼성전자·하이닉스 외국인·기관·연기금 순매수. 기간: 2000-01-01부터 오늘까지
  - fred: `rate_us_2y_fred`. 기간: 2000-01-01부터 오늘까지
- [ ] **Step 3: 실행 후 같은 조회를 다시 한다.** 기존 non-null 칸의 값이 바뀌지 않았는지 검증한다. 무작위 표본 200칸을 실행 전 값과 비교하고, 결과를 로그에 적는다.
- [ ] **Step 4: 원천에서 하나도 받지 못한 컬럼이 있으면 기록한다.** 그 컬럼은 T5의 피처 목록에서 제외하고, 제외는 실험 전에 확정한다.
- [ ] **Step 5: 커밋한다.** 메시지: `S0 backfill run log`. 스크립트와 로그만 커밋한다.

---

### Task 3a: 원문 입력 그룹 보완 (2026-12-20 사용자 승인)

배경: Task 3 백필 뒤 원문 입력 그룹(SPEC-§1.1-01 ~ SPEC-§1.1-07, PAPER-§2.1-08 ~ PAPER-§2.1-11)과 대조한 결과,
설계에서 AMD, SOXX, SMH, SOXL, SPY, QQQ가 빠져 있었다. 또 FRED CSV가 403을 돌려줘 2년물을 받지 못했다.
받을 수 없는 항목(수급, VKOSPI, 펀더멘털/산업)은 `DEVIATIONS.md`에 기록했다.

**Files:**
- Modify: `services/data_gateway/market_data_lake/market_data_catalog.py`
- Create: `services/data_gateway/market_data_lake/providers/treasury_wide_provider.py`
- Modify: `pipelines/backfill_wide_market_data.py` (`treasury` provider 추가, FRED 분기 정리)
- Modify: `scripts/s0_backfill.ps1`, `docs/research/s0/backfill_log.md` (추가 실행 기록)
- Test: `tests/unit/test_market_data_catalog_s0.py`, `tests/unit/test_treasury_wide_provider.py`, `tests/unit/test_wide_fill_nulls.py`

**Interfaces:**
- Produces:
  - 카탈로그 새 컬럼(yfinance): `us_amd_close`, `us_amd_volume`. ETF 6종 `soxx`, `smh`, `soxl`, `spy`, `qqq`의 `_close`, `_volume`. 이름은 기존 접두사 관례를 따르고, 구현자가 정해 보고한다.
  - 카탈로그 새 컬럼(treasury): `rate_us_2y_ust`("2 Yr"), `rate_us_10y_ust`("10 Yr"), `rate_us_2y_10y_spread_ust`(파생: DB에 저장된 `rate_us_10y_ust − rate_us_2y_ust`, 같은 날짜 쌍만, ffill 없음)
  - 카탈로그에서 `rate_us_2y_fred`, `rate_us_2y_10y_spread_fred`를 뺀다. DB의 빈 컬럼은 지우지 않는다(DROP 금지).
  - `TreasuryWideProvider.fetch(columns, start: date, end: date) -> tuple[list[MarketDataPoint], list[missing]]`. 원천은 미국 재무부 Daily Treasury Par Yield Curve Rates 연도별 CSV이다(`https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/<YEAR>/all?type=daily_treasury_yield_curve&field_tdr_date_value=<YEAR>&page&_format=csv`). 날짜 형식은 MM/DD/YYYY이고, 빈 칸은 건너뛴다. 연도별 실패는 missing으로 기록하고, 다른 연도는 계속 받는다.

- [ ] **Step 1: 테스트를 작성한다.**
  - 카탈로그: 새 컬럼 11개가 있고, `*_fred` 두 컬럼은 없다.
  - provider: fixture CSV(MM/DD/YYYY, "2 Yr"·"10 Yr" 열, 빈 칸 1개 포함)를 파싱하면 float 값이 나오고, 빈 칸은 빠지고, 범위 밖 날짜는 걸러진다. `httpx`는 mock으로 대체한다.
  - 백필 e2e(SQLite, `fill_nulls_only=True`): 기존 2Y 칸은 유지되고, spread는 저장된 값으로 계산된다. Task 2의 FRED 테스트와 같은 형태다.
  - 한 연도에서 오류가 나도 다른 연도는 저장되고, 오류가 난 연도는 missing에 기록된다.
- [ ] **Step 2: 실패 확인, 구현, 통과 확인.** `tests/unit`, `tests/hooks`, `tests/integration`이 PASS여야 한다.
- [ ] **Step 3: 커밋한다.** 메시지: `Catalog: add AMD and semiconductor/market ETFs, Treasury 2y/10y`
- [ ] **Step 4: 실데이터 백필(`--fill-nulls-only`, 2000-01-01부터 오늘까지)을 한다.** 순서는 yfinance(새 컬럼이 속한 scope)를 먼저, treasury를 다음으로 한다. 실행 전후에 Task 3과 같은 방식으로 기존 non-null 칸 200개 표본이 바뀌지 않았는지 검증하고, 결과를 로그에 추가한다.
- [ ] **Step 5: 커밋한다.** 메시지: `S0 backfill run log: ETFs, AMD, Treasury rates`

---

### Task 4: KRX 달력과 시점 정렬 규칙

**Files:**
- Create: `src/tchin/data/calendar.py`, `src/tchin/data/point_in_time.py`, `configs/data_contract.yaml`
- Test: `tests/test_leakage.py`, `tests/unit/tchin/test_point_in_time.py`

**Interfaces:**
- Produces:
  - `krx_trading_days(raw: pd.DataFrame) -> pd.DatetimeIndex`: `kr_005930_close`가 non-null인 날짜를 거래일로 본다.
  - `AvailabilityRule` enum: `KR_SAME_DAY`, `US_PREV_SESSION`, `GLOBAL_LAG1`, `KR_NIGHT_PREV`, `UST_LAG2`
  - `load_contract(path="configs/data_contract.yaml") -> dict[str, AvailabilityRule]`: 컬럼별 규칙과 최대 age(거래일 수)를 읽는다.
  - `align_point_in_time(raw: pd.DataFrame, contract, *, max_age: int) -> pd.DataFrame`
    - 인덱스는 KRX 거래일 t다.
    - 컬럼마다 값, `<col>__mask`(0/1), `<col>__age`(마지막 관측 이후 지난 KRX 거래일 수)가 붙는다.
    - age가 `max_age`를 넘으면 값을 NaN으로, mask를 1로 둔다. (`# REQ: SPEC-§1.2-05, PAPER-§2.2-03`)

규칙 정의는 설계 §5를 따른다.
- `KR_SAME_DAY`: 한국 주식·지수·한국 금리. 행 t에 날짜 t의 값을 넣는다.
- `US_PREV_SESSION`: 미국 주식·지수·VIX·미국 금리·공포탐욕지수. 미국 날짜 d < t인 가장 최근 값을 넣는다. 원천 테이블의 같은 날짜 d=t 값은 쓰지 않는다.
- `GLOBAL_LAG1`: 환율·원자재·DXY. d ≤ t−1(KRX 직전 거래일 이하)인 가장 최근 값을 넣는다.
- `KR_NIGHT_PREV`: 야간선물. KRX 직전 거래일 t−1의 값을 넣는다.
- `UST_LAG2`: `rate_us_2y_ust`, `rate_us_10y_ust`, `rate_us_2y_10y_spread_ust`(미국 재무부 일별 금리표). 미국 날짜 d ≤ t−2 달력일인 가장 최근 값을 넣는다.
- 수급(pykrx): S0에서는 입력에서 뺀다(자료 확보 불가, `DEVIATIONS.md` SPEC-§1.1-01, 2026-12-20 승인). 계약 파일에 넣지 않는다.
- 새 ETF·AMD(`us_amd_*`, SOXX·SMH·SOXL·SPY·QQQ 컬럼): `US_PREV_SESSION`.

- [ ] **Step 1: 테스트를 작성한다** (`tests/test_leakage.py`, fixture DataFrame 사용).
  - `test_us_same_date_value_not_used`: 원천의 2021-03-03 행에 `us_nvda_close`=999가 있고, 2021-03-02에 100이 있으면, 정렬 결과 행 2021-03-03의 값은 100이다.
  - `test_us_holiday_kr_open`: 미국 휴장일(2021-07-05)의 다음 KRX 거래일 행은 2021-07-02의 미국 값을 쓰고, age는 1 이상이다.
  - `test_kr_holiday_rows_absent`: 한국 휴장일 날짜는 결과 인덱스에 없다.
  - `test_global_lag1`: 행 t의 `fx_usd_krw_close`는 원천 t−1의 값이다.
  - `test_night_futures_prev_day`
  - `test_ust_lag2`
  - `test_late_start_series_masked`: 2019년에 시작하는 시계열은 2018년 행에서 mask=1이고 값은 NaN이다. 행 개수는 줄지 않는다.
  - `test_age_cap_no_unlimited_ffill`: `max_age=5`이면 6거래일째부터 NaN과 mask=1이 된다.
  - `test_every_column_has_rule`: 피처로 쓰는 모든 컬럼에 계약 규칙이 있다. 없으면 `KeyError`가 난다.
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현한다.** `pd.merge_asof(direction="backward")`를 쓰되, 규칙별로 기준 시각을 이동해 엄격히 이전 값만 고른다. `# REQ: SPEC-§1.2-01, SPEC-§1.2-02, SPEC-§1.2-03, SPEC-§8.1-05, PAPER-§2.2-02` 주석을 단다.
- [ ] **Step 4: 통과 확인.** `tests/test_leakage.py`, `tests/unit`을 돌린다.
- [ ] **Step 5: 커밋한다.** 메시지: `Point-in-time alignment with per-column availability contract`

---

### Task 5: 피처, 타깃, 스냅샷, manifest

**Files:**
- Create: `src/tchin/data/features.py`, `src/tchin/data/dataset.py`, `src/tchin/data/source.py`
- Create: `configs/features.yaml`(설계 §4의 확정 컬럼 목록. T3에서 제외된 컬럼을 반영한다)
- Modify: `.gitignore`(`data/clean/**/*.parquet`)
- Test: `tests/unit/tchin/test_dataset.py`

**Interfaces:**
- Consumes: `align_point_in_time`, `load_contract`, `load_splits`
- Produces:
  - `read_wide_table(database_url: str, columns: list[str]) -> pd.DataFrame`: 읽기 전용 SELECT만 한다. 접속에 실패하면 `SourceUnavailable`을 낸다.
  - `make_features(pit: pd.DataFrame, cfg) -> pd.DataFrame`
    - 가격은 로그수익률, 거래량은 `log1p` 차분, 금리와 공포탐욕지수는 차분, VIX는 로그수익률로 바꾼다.
    - 삼성전자 OHLC로 `log(high/low)`, `log(close/open)`을 만든다.
    - mask와 age 컬럼은 그대로 둔다. (`# REQ: SPEC-§1-04, SPEC-§1.1-01~07`)
  - `make_targets(close: pd.Series, horizons) -> pd.DataFrame`: 컬럼은 `y_h1 … y_h120`이고 값은 `log(P_{t+h}/P_t)`, 미래가 없으면 NaN이다.
  - `build_snapshot(out_dir: Path, *, database_url: str) -> SnapshotManifest`
    - `data/clean/s0_v<N>/dataset.parquet`를 만든다.
    - manifest를 `data/manifests/s0_v<N>.json`에 쓴다. 이 파일은 git에 포함한다.
    - manifest 필드: `version`, `created_at`, `sha256`, `rows`, `date_min`, `date_max`, `feature_columns`, `target_columns`, `contract_sha256`, `features_cfg_sha256`, `source_columns_nonnull`
    - 실패하면 임시 파일을 지우고 예외를 낸다. 부분 스냅샷은 남기지 않는다.

- [ ] **Step 1: 테스트를 작성한다.**
  - `test_target_formula`: close가 [100, 110, 121]이면 y_h1 = [log 1.1, log 1.1, NaN]이다.
  - `test_split_2018_continuity`: fixture의 2018-04-30 → 2018-05-04 분할 조정 종가에서 로그수익률의 절댓값이 log(50)×0.5보다 작다.
  - `test_snapshot_atomic_on_source_failure`: `read_wide_table`이 `SourceUnavailable`을 내면 `out_dir`에 parquet이 없다.
  - `test_manifest_hash_matches_file`
  - `test_feature_list_frozen`: `configs/features.yaml`의 컬럼 집합이 설계 §4의 유지·추가 목록과 같다. 제외된 종목 컬럼(`kr_005380`, `us_tsla` 등)은 0개이고 `risk_vix_close`가 없다.
- [ ] **Step 2: 실패 확인**
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인**
- [ ] **Step 5: 실데이터 스냅샷을 만든다.** `PYTHONPATH=. .venv/Scripts/python.exe -m src.tchin.data.dataset --build`로 `s0_v1`을 만들고 manifest를 커밋한다.
- [ ] **Step 6: 커밋한다.** 메시지: `Features, targets, atomic snapshot with manifest (s0_v1)`

---

### Task 6: walk-forward fold와 P 잠금 가드

**Files:**
- Create: `src/tchin/train/walk_forward.py`
- Test: `tests/unit/tchin/test_walk_forward.py`(P 가드 테스트는 `tests/test_leakage.py`에 추가)

**Interfaces:**
- Consumes: `SplitsConfig`
- Produces:
  - `Fold`(dataclass): `fold_id: int`, `train: pd.DatetimeIndex`, `search: pd.DatetimeIndex`, `confirm: pd.DatetimeIndex`
  - `make_folds(dates: pd.DatetimeIndex, cfg: SplitsConfig) -> list[Fold]`: expanding train, 그다음 search, 그다음 confirm 순서로 `step_days`만큼 전진한다.
  - `label_mask(dates, h: int, cutoff: pd.Timestamp) -> np.ndarray[bool]`: t+h(거래일 기준)가 cutoff 이전에 끝나는 t만 True다. (`# REQ: SPEC-§8.1-02, SPEC-§8.1-03`)
  - `assert_pre_p(dates, cfg)`: P 시작일 이상인 날짜가 하나라도 있으면 `PLockViolation`을 낸다.
  - 각 구간에서 학습에 쓰는 표본은 `label_mask(..., cutoff=다음 구간 시작일)`과 `label_mask(..., cutoff=cfg.p_start)`를 모두 통과한 것만이다.

- [ ] **Step 1: 테스트를 작성한다.**
  - `test_no_fold_touches_p`: 모든 fold의 모든 구간 날짜가 2024-12-19 미만이다.
  - `test_label_crossing_p_excluded`: t=2024-10-01, h=120이면 t+h가 P 안이므로 mask는 False다.
  - `test_purge_between_train_and_search`: h=60에서, train 마지막 60거래일 표본은 search 시작일을 cutoff로 하면 False다.
  - `test_assert_pre_p_raises`
  - `test_folds_expanding_and_ordered`
- [ ] **Step 2–4: 실패 확인, 구현, 통과 확인**
- [ ] **Step 5: 커밋한다.** 메시지: `Walk-forward folds with label expiry, purge and P lock guard`

---

### Task 7: 평가 지표와 블록 부트스트랩

**Files:**
- Create: `src/tchin/evaluation/forecast.py`, `src/tchin/evaluation/calibration.py`, `src/tchin/evaluation/bootstrap.py`
- Test: `tests/unit/tchin/test_metrics.py`

**Interfaces:**
- Produces:
  - `r2_oos(y, yhat, y_bench) -> float`: 기준은 역사 평균 예측이다.
  - `mae`, `rmse`
  - `directional_accuracy(y, yhat)`, `mcc(y, yhat)`: 부호 기준이다.
  - `nll(y, dist) -> float`, `crps(y, dist) -> float`
  - `coverage(y, dist, levels=(0.5, 0.8, 0.9, 0.95)) -> dict`
  - `pit(y, dist) -> np.ndarray`
  - `Dist`(dataclass): `family: Literal["t","normal"]`, `loc`, `scale`, `df | None`
  - `block_bootstrap_ci(loss_diff: np.ndarray, block_len: int, n_boot=2000, alpha=0.05, seed=0) -> tuple[float, float]`
  - `block_len_sensitivity(loss_diff, lens=(5, 20, 60, 120)) -> dict`
  - `non_overlapping_subsample(index, h) -> index`
  - 근거: `# REQ: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, SPEC-§8.1-09, SPEC-§8.1-10, PAPER-§7.2-04, PAPER-§7.2-05`
  - 지표 표는 horizon별로만 만든다. horizon 간 raw loss 평균 함수는 만들지 않는다.

- [ ] **Step 1: 테스트를 작성한다.**
  - `test_r2_oos_perfect_and_bench`: yhat=y이면 1.0, yhat=y_bench이면 0.0이다.
  - `test_mcc_known`: 손으로 계산한 혼동행렬 값과 일치한다.
  - `test_normal_nll_matches_scipy`
  - `test_t_crps_against_sampling`: 몬테카를로 추정값과의 오차가 1e-2 이하다.
  - `test_coverage_calibrated_normal`: 표준정규 표본 10만 개에서 90% 커버리지가 0.9±0.005다.
  - `test_pit_uniform`
  - `test_block_bootstrap_ci_contains_mean`
  - `test_non_overlapping_step_equals_h`
- [ ] **Step 2–4: 실패 확인, 구현, 통과 확인.** Student-t CRPS는 닫힌 형태 공식을 쓰고, 출처를 주석에 남긴다.
- [ ] **Step 5: 커밋한다.** 메시지: `Forecast, calibration metrics and block bootstrap`

---

### Task 8: 기준 모형 인터페이스와 1묶음 8종

**Files:**
- Create: `src/tchin/models/baselines/base.py`, `naive.py`(random walk, 역사 평균), `linear.py`(Elastic Net), `econometric.py`(ARIMAX, VAR, GARCH-t), `trees.py`(LGBM, XGB)
- Create: `configs/baseline.yaml`(모형별 고정 탐색 격자. 모형마다 설정 수가 같다)
- Test: `tests/unit/tchin/test_baselines_batch1.py`

**Interfaces:**
- Consumes: `Dist`
- Produces:
  - `class Baseline(Protocol)`: `name: str`, `fit(X: pd.DataFrame, y: pd.Series) -> None`, `predict(X) -> Dist`
  - `ResidualT(model)`: 래퍼. fit할 때 훈련 잔차로 Student-t의 scale과 df를 적합한다. 결과 표에는 `dist_source="residual_t"`로 표기한다(설계 §6).
  - `build_baseline(name: str, params: dict) -> Baseline`. name은 `rw`, `hist_mean`, `elastic_net`, `arimax`, `var`, `garch_t`, `lgbm`, `xgb` 중 하나다.
  - 입력 X는 같은 피처 행렬이다(설계 §8.5).
    - 표준화는 fold 훈련 구간 통계로 한다.
    - NaN은 0으로 채우고, mask 컬럼을 포함한다.
    - 시퀀스 입력은 lookback L=60 창이다. L은 baseline.yaml에 고정한다.
    - 공통 변환 함수는 `prepare_X(df, train_index) -> pd.DataFrame` 하나만 둔다.
  - `rw`는 수익률 0을 예측하고, `hist_mean`은 훈련 구간 평균 y_h를 예측한다. `garch_t`와 `arimax`는 자체 분포를 쓴다(`dist_source="native"`).
  - XGB는 명세 P0의 "XGB lag"이고, LGBM은 명세와 논문 공통의 "LGBM lag"이다.

- [ ] **Step 1: 테스트를 작성한다.**
  - `test_all_batch1_build_and_predict`: 합성 AR(1) 데이터 300행에서 8종이 모두 `fit`과 `predict`를 통과하고, `Dist.loc` 길이가 맞으며 `scale > 0`이다.
  - `test_prepare_X_uses_train_stats_only`: 검증 구간 값을 극단값으로 바꿔도 훈련 구간 표준화 결과가 같다.
  - `test_same_feature_matrix_for_all`: 8종이 받는 X의 컬럼 집합이 같다.
  - `test_grid_budget_equal`: baseline.yaml에서 모형별 설정 수가 같다.
  - `test_rw_predicts_zero`, `test_hist_mean_train_only`
- [ ] **Step 2–4: 실패 확인, 구현, 통과 확인**
- [ ] **Step 5: 커밋한다.** 메시지: `Baseline interface and batch-1 P0 models`

---

### Task 9: P0 실행기와 실험 기록

**Files:**
- Create: `src/tchin/train/run_p0.py`, `src/tchin/train/manifest.py`
- Test: `tests/unit/tchin/test_run_p0.py`

**Interfaces:**
- Consumes: 스냅샷 로더, `make_folds`, `label_mask`, `assert_pre_p`, `build_baseline`, 지표 함수
- Produces:
  - CLI: `python -m src.tchin.train.run_p0 --snapshot s0_v1 --batch 1|2 [--models ...] [--run-id ...] [--n-jobs N]`
  - `--n-jobs` 기본값은 `os.cpu_count() - 2`이다.
    - 1묶음은 (모형, 설정, horizon) 단위로 프로세스 병렬 실행한다(`concurrent.futures.ProcessPoolExecutor`).
    - 결과는 병렬 여부와 관계없이 같아야 한다. 시드는 고정하고, 결과를 정렬해서 저장한다.
    - 2묶음(GPU)은 순차 실행한다.
  - 동작은 다음 순서다. 모형 × 설정 × horizon마다 fold별로 아래를 반복한다.
    - train으로 fit하고 search에서 평가해 설정을 고른다.
    - train+search로 다시 fit한다. 이때도 label_mask를 적용한다.
    - confirm을 예측한다.
  - 비교표에는 confirm 성적만 들어간다. (`# REQ: SPEC-§8.1-01`)
  - 산출물은 `experiments/<run_id>/` 아래에 둔다.
    - `config.yaml`: baseline.yaml과 splits.yaml의 사본
    - `manifest.json`: `run_id`, `git_commit`, `snapshot_version`, `snapshot_sha256`, `seeds`, `python`, `packages`, `started_at`, `finished_at`, `models`, `batch`
    - `predictions.parquet`: `model`, `horizon`, `fold`, `date`, `y`, `loc`, `scale`, `df`, `dist_source`, `chosen_params`
    - `metrics.csv`: model × horizon별로 모든 지표와 부트스트랩 CI를 담는다. R²_OOS와 NLL 차이는 역사 평균 대비 값이다.
    - `summary.md`: 코드가 metrics.csv로 생성한다. 사람이나 LLM이 수치를 쓰지 않는다.
  - 실행 시작 시 사용하는 모든 날짜에 `assert_pre_p`를 적용한다.

- [ ] **Step 1: 테스트를 작성한다.**
  - `test_run_p0_end_to_end_synthetic`: 합성 스냅샷 fixture로 1묶음 중 `rw`, `hist_mean`, `elastic_net`을 2개 fold로 돌린다. 산출물 5개 파일이 모두 생기고 manifest 필드가 전부 채워져야 한다.
  - `test_parallel_equals_serial`: `--n-jobs 1`과 `--n-jobs 4`로 돌린 metrics.csv가 같아야 한다.
  - `test_confirm_only_in_metrics`: predictions의 날짜는 모두 confirm 구간에 속한다.
  - `test_run_refuses_p_dates`: P 이후 날짜가 섞인 fixture에서는 `PLockViolation`이 난다.
  - `test_summary_numbers_match_metrics`: summary.md의 숫자가 metrics.csv의 값과 같다(파싱해서 비교).
- [ ] **Step 2–4: 실패 확인, 구현, 통과 확인**
- [ ] **Step 5: 커밋한다.** 메시지: `P0 runner with nested search/confirm and experiment manifest`

---

### Task 10: 1묶음 실데이터 실행 (운영 task)

**Files:**
- Create: `docs/research/s0/p0_batch1.md`(summary.md를 그대로 옮기고 실행 정보를 붙인다)
- `experiments/<run_id>/`는 manifest, config, metrics, summary를 커밋하고 predictions.parquet은 커밋하지 않는다(`.gitignore`).

- [ ] **Step 1: 실행한다.** `PYTHONPATH=. .venv/Scripts/python.exe -m src.tchin.train.run_p0 --snapshot s0_v1 --batch 1`을 백그라운드로 돌린다.
- [ ] **Step 2: 산출물을 검증한다.** 모형 8종 × horizon 5개 행이 모두 있는지, NaN 지표가 없는지 확인한다. NaN이 있으면 원인을 적는다.
- [ ] **Step 3: 결과 문서를 쓴다.** 수치는 summary.md에서 복사만 한다.
- [ ] **Step 4: 커밋한다.** 메시지: `P0 batch 1 results (confirm folds only)`

---

### Task 11: 2묶음 딥러닝 5종

**Files:**
- Create: `src/tchin/models/baselines/deep.py`(neuralforecast 래퍼: DLinear, TCN, PatchTST, iTransformer, TimeXer)
- Modify: `configs/baseline.yaml`(2묶음 격자. 설정 수는 1묶음과 같고 시드는 3개)
- Test: `tests/unit/tchin/test_baselines_batch2.py`

**Interfaces:**
- Produces:
  - `build_baseline(name)`에 `dlinear`, `tcn`, `patchtst`, `itransformer`, `timexer`를 추가한다.
  - 외생변수는 같은 피처 행렬을 쓴다. 미래 외생변수는 쓰지 않고 과거 외생변수만 쓴다.
  - 조기 종료는 search 구간을 기준으로 한다. 에폭은 라이브러리 기본값 이상이다.
  - GPU로 학습한다(`accelerator="gpu"`). CUDA를 쓸 수 없으면 CPU로 몰래 바꾸지 말고 `RuntimeError`로 멈춘다. 테스트에서만 CPU를 허용한다.
  - 예측 기간은 모형 하나로 처리한다. 모형마다 1~120 거래일을 한 번에 출력하는 multi-output 모형(`h=120`)을 학습하고, 출력에서 1·5·20·60·120 위치를 꺼내 쓴다. 이렇게 해도 레이블 만기·purge 마스크는 horizon별로 적용한다(`# REQ: SPEC-§8.1-02, SPEC-§8.1-03`). 학습 표본은 가장 긴 horizon 기준 마스크를 통과한 것만 쓴다.
  - 재학습은 1묶음과 같은 fold마다(`step_days`) 한다. 재학습 간격을 넓히지 않는다.
  - 예측 분포는 `ResidualT` 래퍼로 붙인다.
  - 시드 3개의 평균 예측을 쓰고, 시드별 결과는 predictions에 따로 남긴다.

- [ ] **Step 1: 테스트를 작성한다.**
  - `test_deep_models_smoke`: 합성 데이터 400행에서, 테스트 전용 설정(`max_steps=5`)으로 5종이 모두 fit과 predict를 통과한다.
  - `test_deep_no_future_exog`: 래퍼가 neuralforecast에 미래 외생변수(`futr_exog_list`)를 넘기지 않는다.
  - `test_seed_count_three`
- [ ] **Step 2–4: 실패 확인, 구현, 통과 확인**
- [ ] **Step 5: 커밋한다.** 메시지: `Batch-2 deep P0 baselines via neuralforecast`

---

### Task 12: 2묶음 실행과 P0 완료 보고 (운영 task)

**Files:**
- Create: `docs/research/s0/p0_complete.md`
- Create: `src/tchin/train/p0_report.py`(1·2묶음 metrics.csv를 합쳐 표를 만든다)
- Test: `tests/unit/tchin/test_p0_report.py`

- [ ] **Step 1: 테스트를 작성한다.** `test_report_requires_all_12`: 13종 중 하나라도 빠지면 `P0Incomplete`가 나고 완료 표를 만들지 않는다. 모형 이름 목록은 명세 SPEC-§8.2-01과 논문 PAPER-§7.1-08의 합집합으로 코드에 고정한다.
- [ ] **Step 2: 구현과 통과 확인**
- [ ] **Step 2.5: 시험 실행으로 시간을 잰다.** 딥러닝 5종을 fold 1개, 설정 1개, 시드 1개로 돌려 모형별 실제 소요 시간을 잰다. 전체 예상 시간을 계산해 `docs/research/s0/p0_complete.md`의 실행 정보에 적는다. 예상이 24시간을 넘으면 본 실행 전에 멈추고 보고한다.
- [ ] **Step 3: 2묶음을 실행한다.** `python -m src.tchin.train.run_p0 --snapshot s0_v1 --batch 2`를 백그라운드로 돌린다. 오래 걸리는 작업이다.
- [ ] **Step 4: `p0_report`로 완료 표를 만든다.** 내용은 다음과 같다.
  - horizon별 primary 지표 순위: 1·60·120일의 R²_OOS, NLL
  - 보조 지표
  - 부트스트랩 CI
  - block length 민감도
  - 문서 끝에 "P0 완료"를 선언하고, 확증 구간 P는 아직 평가하지 않았다고 명시한다.
- [ ] **Step 5: 커밋한다.** 메시지: `P0 batch 2 results and P0 completion report`
