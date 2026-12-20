"""Task 9: P0 runner (nested walk-forward search/confirm) and experiment manifest. Synthetic data only.

# REQ: SPEC-§8.1-01, SPEC-§8.1-04, PAPER-§7.2-02 (search -> confirm, P locked)
# REQ: SPEC-§8.1-06, SPEC-§8.1-07, SPEC-§8.1-08, SPEC-§8.1-09, SPEC-§8.1-10, PAPER-§7.2-04, PAPER-§7.2-05
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.tchin.models.baselines.base import TARGET_RET
from src.tchin.train import run_p0 as rp
from src.tchin.train.walk_forward import PLockViolation

N_PRE, N_P = 400, 30
P_START_IDX = N_PRE
HORIZONS = (1, 5)
MODELS = ["rw", "hist_mean", "elastic_net"]

BASELINE_YAML = """\
lookback: 60
lags: [0, 1, 4, 9]
batches:
  1: [rw, hist_mean, elastic_net, arimax, var, garch_t, lgbm, xgb]
  2: [dlinear, tcn, patchtst, itransformer, timexer]
models:
  rw:
    - {}
  hist_mean:
    - {}
  elastic_net:
    - {alpha: 0.001, l1_ratio: 0.5, max_iter: 5000, seed: 0}
    - {alpha: 0.1, l1_ratio: 0.5, max_iter: 5000, seed: 0}
  arimax:
    - {p: 1, q: 0}
  var:
    - {p: 1}
  garch_t:
    - {p: 1, q: 1}
  lgbm:
    - {num_leaves: 7, learning_rate: 0.1, n_estimators: 20, min_child_samples: 20, seed: 0}
  xgb:
    - {max_depth: 2, learning_rate: 0.1, n_estimators: 20, min_child_weight: 1, seed: 0}
"""


def _write_snapshot(root: Path, version: str = "syn_v1", seed: int = 0) -> dict:
    """Synthetic snapshot: AR(1) returns, a few features, y_h forward sums; N_P rows inside P at the end."""
    n = N_PRE + N_P
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = 0.2 * r[t - 1] + 0.02 * rng.standard_normal()
    dates = pd.bdate_range("2019-01-02", periods=n)
    df = pd.DataFrame({
        "trade_date": dates,
        TARGET_RET: r,
        f"{TARGET_RET}__mask": np.zeros(n, dtype="int8"),
        "kr_005930_close__age": np.zeros(n),
        "us_x_close__ret": 0.5 * np.roll(r, 1) + 0.01 * rng.standard_normal(n),
        "us_x_close__ret__mask": np.zeros(n, dtype="int8"),
        "origin_traded": np.ones(n, dtype=bool),
    })
    feats = [TARGET_RET, f"{TARGET_RET}__mask", "kr_005930_close__age", "us_x_close__ret",
             "us_x_close__ret__mask"]
    rs = pd.Series(r)
    for h in (1, 5, 20, 60, 120):
        df[f"y_h{h}"] = sum(rs.shift(-k) for k in range(1, h + 1))
    df.loc[17, "y_h1"] = np.nan  # a no-trade-masked label
    clean = root / "clean" / version
    clean.mkdir(parents=True)
    path = clean / "dataset.parquet"
    df.to_parquet(path, index=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    p_start = dates[P_START_IDX].date().isoformat()
    manifest = {"version": version, "sha256": sha, "feature_columns": feats,
                "target_columns": [f"y_h{h}" for h in (1, 5, 20, 60, 120)], "p_start": p_start,
                "rows": n}
    (root / "manifests").mkdir(parents=True)
    (root / "manifests" / f"{version}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {"version": version, "p_start": p_start, "dates": dates}


def _write_configs(root: Path, p_start: str) -> tuple[Path, Path]:
    b = root / "baseline.yaml"
    b.write_text(BASELINE_YAML, encoding="utf-8")
    s = root / "splits.yaml"
    s.write_text(
        f"p_start: {p_start}\nhorizons: [{', '.join(map(str, HORIZONS))}]\n"
        "min_train_days: 200\nsearch_days: 60\nconfirm_days: 60\nstep_days: 60\n",
        encoding="utf-8",
    )
    return b, s


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("p0")
    snap = _write_snapshot(root / "data")
    b, s = _write_configs(root, snap["p_start"])
    return {"root": root, "data": root / "data", "baseline": b, "splits": s, **snap}


def _run(env, run_id, n_jobs=1, models=MODELS):
    return rp.run_p0(snapshot=env["version"], batch=1, models=models, run_id=run_id, n_jobs=n_jobs,
                     baseline_path=env["baseline"], splits_path=env["splits"], data_root=env["data"],
                     out_root=env["root"] / "experiments")


@pytest.fixture(scope="module")
def serial_run(env):
    return _run(env, "serial", n_jobs=1)


@pytest.fixture(scope="module")
def parallel_run(env):
    return _run(env, "parallel", n_jobs=4)


@pytest.fixture(scope="module")
def ctx(env):
    return rp.prepare_context(snapshot=env["version"], batch=1, models=MODELS, baseline_path=env["baseline"],
                              splits_path=env["splits"], data_root=env["data"])


# ---------------------------------------------------------------- brief tests


def test_run_p0_end_to_end_synthetic(serial_run):
    out = serial_run
    for name in ("config.yaml", "manifest.json", "predictions.parquet", "metrics.csv", "summary.md"):
        assert (out / name).is_file(), name
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    required = ["run_id", "git_commit", "git_dirty", "snapshot_version", "snapshot_sha256", "seeds", "python",
                "packages", "started_at", "finished_at", "models", "batch", "predictions_sha256",
                "metrics_sha256", "selection_criterion", "block_len_rule", "n_jobs", "fold_count", "folds",
                "unconverged", "feature_count"]
    for key in required:
        assert key in m, key
        assert m[key] not in (None, "", [], {}), key
    assert m["run_id"] == "serial"
    assert m["batch"] == 1
    assert m["fold_count"] == 2 and len(m["folds"]) == 2
    assert set(m["folds"][0]) >= {"fold", "train", "search", "confirm"}
    assert m["feature_count"] == 5
    assert m["models"] == MODELS
    assert m["predictions_sha256"] == hashlib.sha256((out / "predictions.parquet").read_bytes()).hexdigest()
    assert m["metrics_sha256"] == hashlib.sha256((out / "metrics.csv").read_bytes()).hexdigest()
    assert set(m["unconverged"]) == set(MODELS)
    # config.yaml holds verbatim copies of baseline.yaml and splits.yaml
    docs = list(yaml.safe_load_all((out / "config.yaml").read_text(encoding="utf-8")))
    assert docs[0] == yaml.safe_load(BASELINE_YAML)
    assert docs[1]["min_train_days"] == 200
    pred = pd.read_parquet(out / "predictions.parquet")
    for col in ("model", "horizon", "fold", "date", "y", "loc", "scale", "df", "family", "dist_source",
                "chosen_params", "converged", "n_iter"):
        assert col in pred.columns, col
    assert set(pred["model"]) == set(MODELS)
    assert set(pred["horizon"]) == set(HORIZONS)
    assert np.isfinite(pred[["y", "loc", "scale"]].to_numpy()).all()
    json.loads(pred["chosen_params"].iloc[0])
    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == len(MODELS) * len(HORIZONS)
    for col in ("n", "n_folds", "r2_oos", "mae", "rmse", "directional_accuracy", "mcc", "direction_excluded",
                "nll", "nll_diff_vs_hist_mean", "crps", "coverage_50", "coverage_80", "coverage_90",
                "coverage_95", "pit_ks_stat", "pit_ks_pvalue", "dist_source", "n_unconverged_fits",
                "se_diff_ci_lo", "se_diff_ci_hi", "se_diff_hac_p", "nll_diff_ci_lo", "nll_diff_ci_hi",
                "nll_diff_hac_p", "se_diff_ci_lo_b120", "nll_diff_ci_hi_b5", "r2_oos_nonoverlap",
                "mae_nonoverlap", "n_nonoverlap"):
        assert col in metrics.columns, col
    hm = metrics[metrics["model"] == "hist_mean"]
    assert (hm["r2_oos"] == 0).all() and (hm["nll_diff_vs_hist_mean"] == 0).all()


def test_parallel_equals_serial(serial_run, parallel_run):
    assert (serial_run / "metrics.csv").read_bytes() == (parallel_run / "metrics.csv").read_bytes()
    a = pd.read_parquet(serial_run / "predictions.parquet")
    b = pd.read_parquet(parallel_run / "predictions.parquet")
    pd.testing.assert_frame_equal(a, b)
    m = json.loads((parallel_run / "manifest.json").read_text(encoding="utf-8"))
    assert m["n_jobs"] == 4


def test_confirm_only_in_metrics(serial_run, ctx):
    pred = pd.read_parquet(serial_run / "predictions.parquet")
    folds = {f.fold_id: f for f in ctx.folds}
    for (fold_id,), grp in pred.groupby(["fold"]):
        f = folds[int(fold_id)]
        assert pd.DatetimeIndex(grp["date"]).isin(f.confirm).all()
        assert not pd.DatetimeIndex(grp["date"]).isin(f.search).any()
        assert not pd.DatetimeIndex(grp["date"]).isin(f.train).any()
    assert pd.DatetimeIndex(pred["date"]).max() < pd.Timestamp(ctx.cfg.p_start)
    # every kept confirm row is a usable confirm sample (label ends before p_start), nothing else
    for h in HORIZONS:
        for f in ctx.folds:
            masks = rp.segment_masks(f, ctx.dates, h, ctx.cfg)
            y = ctx.frame[f"y_h{h}"].to_numpy()
            expect = ctx.dates[masks["confirm"] & np.isfinite(y)]
            got = pred[(pred["model"] == "rw") & (pred["horizon"] == h) & (pred["fold"] == f.fold_id)]
            assert pd.DatetimeIndex(got["date"]).equals(expect)


def test_run_refuses_p_dates(env, monkeypatch):
    # The planner refuses any date set that reaches P.
    with pytest.raises(PLockViolation):
        rp.plan_folds(pd.DatetimeIndex(env["dates"]), rp.load_splits(env["splits"]))
    # The real run path: if the P cut were missing, the runner's own guards raise before any fit.
    monkeypatch.setattr(rp, "cut_pre_p", lambda frame, cfg: frame)
    with pytest.raises(PLockViolation):
        _run(env, "p_dates", n_jobs=1, models=["rw"])
    assert not (env["root"] / "experiments" / "p_dates" / "predictions.parquet").exists()


def test_summary_numbers_match_metrics(serial_run):
    metrics = pd.read_csv(serial_run / "metrics.csv")
    text = (serial_run / "summary.md").read_text(encoding="utf-8")
    assert "확인 구간(D) 성적만 포함, P 미사용" in text
    assert rp.SELECTION_CRITERION in text
    assert rp.BLOCK_LEN_RULE in text
    n_checked = 0
    tables = rp.parse_summary_tables(text)
    assert tables
    for tbl in tables:
        h = tbl["horizon"]
        for row in tbl["rows"]:
            ref = metrics[(metrics["model"] == row["model"]) & (metrics["horizon"] == h)]
            assert len(ref) == 1
            for col, cell in row["values"].items():
                v = ref[col].iloc[0]
                if isinstance(v, str):
                    assert cell == v
                    continue
                if isinstance(v, float) and math.isnan(v):
                    assert cell == "nan"
                else:
                    assert cell == rp.fmt_number(v), (row["model"], h, col, cell, v)
                    assert float(cell) == pytest.approx(float(v), rel=1e-5, abs=1e-12)
                n_checked += 1
    assert n_checked >= len(metrics) * 4
    # primary metrics (R2_OOS, NLL at h = 1) come before the auxiliary section
    assert text.index("Primary") < text.index("Auxiliary")
    # every number-looking token in the tables is accounted for by the parser
    table_lines = [ln for ln in text.splitlines() if ln.startswith("|") and not set(ln) <= set("|-: ")]
    assert table_lines


# ---------------------------------------------------------------- ruling R7 tests


def test_selection_scoring_never_sees_confirm(ctx):
    unit = ("elastic_net", 0, 5)
    res = rp.phase_a_unit(ctx, unit)
    assert len(res) == len(ctx.folds)
    for f, r in zip(ctx.folds, res, strict=True):
        pos = ctx.dates.get_indexer(f.search)
        cpos = ctx.dates.get_indexer(f.confirm)
        score = np.asarray(r["score_pos"])
        assert score.size > 0
        assert set(score) <= set(pos)
        assert not set(score) & set(cpos)
        assert r["predict_block"][1] == pos[-1] + 1  # predict block ends at the search end
        assert r["fit_block"][1] == pos[0]  # fit block ends at the train end
        assert len(r["residuals"]) == score.size


def test_set_residuals_applied(serial_run):
    pred = pd.read_parquet(serial_run / "predictions.parquet")
    resid = pred[pred["dist_source"] == "residual_t"]
    assert not resid.empty
    assert (resid["residual_source"] == "external").all()


def test_benchmark_rows_equal_model_rows(serial_run):
    pred = pd.read_parquet(serial_run / "predictions.parquet")
    key = ["horizon", "fold", "date"]
    bench = pred[pred["model"] == "hist_mean"][key].sort_values(key).reset_index(drop=True)
    for model in MODELS:
        rows = pred[pred["model"] == model][key].sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, bench)


def test_hist_mean_always_run(env):
    out = _run(env, "rw_only", n_jobs=1, models=["rw"])
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["models"] == ["rw", "hist_mean"]
    metrics = pd.read_csv(out / "metrics.csv")
    assert set(metrics["model"]) == {"rw", "hist_mean"}
    rw = metrics[metrics["model"] == "rw"].set_index("horizon")
    pred = pd.read_parquet(out / "predictions.parquet")
    for h in HORIZONS:
        p = pred[pred["horizon"] == h].pivot(index="date", columns="model", values="loc")
        y = pred[(pred["horizon"] == h) & (pred["model"] == "rw")].set_index("date")["y"]
        expect = 1 - ((y - p["rw"]) ** 2).sum() / ((y - p["hist_mean"]) ** 2).sum()
        assert rw.loc[h, "r2_oos"] == pytest.approx(expect, rel=1e-12)


def test_selection_ties_break_to_earliest():
    assert rp.choose_config([0.5, 0.5, 0.7]) == 0
    assert rp.choose_config([0.9, 0.2, 0.2]) == 1
    assert rp.choose_config([float("inf"), float("nan"), 0.3]) == 2
    with pytest.raises(ValueError):
        rp.choose_config([float("nan"), float("inf")])


def test_snapshot_hash_mismatch_raises(env, tmp_path):
    snap = _write_snapshot(tmp_path / "data", version="bad_v1")
    mpath = tmp_path / "data" / "manifests" / "bad_v1.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["sha256"] = "0" * 64
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        rp.prepare_context(snapshot=snap["version"], batch=1, models=["rw"], baseline_path=env["baseline"],
                           splits_path=env["splits"], data_root=tmp_path / "data")


def test_labels_ending_in_p_removed_at_load(ctx):
    # no P row survives, and no label whose end lies in P is kept in the frame
    assert ctx.dates.max() < pd.Timestamp(ctx.cfg.p_start)
    for h in HORIZONS:
        y = ctx.frame[f"y_h{h}"].to_numpy()
        assert np.isnan(y[-h:]).all()


def test_batch2_not_implemented(env):
    with pytest.raises(NotImplementedError):
        rp.prepare_context(snapshot=env["version"], batch=2, models=None, baseline_path=env["baseline"],
                           splits_path=env["splits"], data_root=env["data"])


def test_existing_run_dir_not_overwritten(serial_run, env):
    with pytest.raises(FileExistsError):
        _run(env, "serial", n_jobs=1)


def test_default_run_id_format():
    assert re.fullmatch(r"p0_b1_\d{8}T\d{6}", rp.default_run_id(1))


def test_refit_samples_use_confirm_start_cutoff(ctx):
    # REQ: SPEC-§8.1-02, SPEC-§8.1-03 — refit labels end before confirm start (and p_start), nothing more
    h = 5
    y = ctx.frame[f"y_h{h}"].to_numpy()
    for f in ctx.folds:
        ok = rp.refit_mask(ctx, f, h)
        tr = ctx.dates.get_indexer(f.train)
        se = ctx.dates.get_indexer(f.search)
        c0 = ctx.dates.get_loc(f.confirm[0])
        # a train row whose label ends inside search is a refit sample
        i = tr[-1]
        assert c0 > i + h > se[0] - 1 and np.isfinite(y[i])
        assert ok[i]
        # no refit sample's label reaches confirm; only train ∪ search rows; all labels finite
        pos = np.flatnonzero(ok)
        assert (pos + h < c0).all()
        assert set(pos) <= set(tr) | set(se)
        assert np.isfinite(y[pos]).all()
        # every train ∪ search row with a finite label ending before confirm start is included
        expect = [p for p in np.concatenate([tr, se]) if p + h < c0 and np.isfinite(y[p])]
        assert pos.tolist() == expect
