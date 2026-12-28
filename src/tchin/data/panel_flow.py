"""Investor flows of the panel stocks from KIS (quotation endpoint only), one raw file per stock; finished stocks are kept.

    python -m src.tchin.data.panel_flow --probe 3    time three stocks, nothing else
    python -m src.tchin.data.panel_flow              collect the rest

No account or order function is used. Keys and the token are read from the environment, held in memory and never printed.
"""
# REQ: SPEC-§1.1-01, PAPER-§2.1-08, SPEC-§1.2-01, SPEC-§1.2-05
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

OUT = Path("data/raw/kis_flow")
FIRST, LAST = "20051026", "20241218"      # earlier flows are zeros that mean "missing"; nothing of the locked period is asked for
PATH, TR = "/uapi/domestic-stock/v1/quotations/investor-trade-by-stock-daily", "FHPTJ04160001"
KEEP = ["stck_bsop_date", "stck_clpr", "acml_vol", "acml_tr_pbmn", "frgn_ntby_tr_pbmn", "orgn_ntby_tr_pbmn", "frgn_ntby_qty", "orgn_ntby_qty"]
RATE_WORDS = ("EGW00201",)                # "too many calls in a second"


class Pace:
    """At most one call every ``gap`` seconds over all threads; the gap grows when the source asks for it."""

    def __init__(self, gap: float):
        self.gap, self.next, self.lock = gap, 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next)
            self.next = at + self.gap
        time.sleep(max(0.0, at - now))

    def slower(self) -> None:
        with self.lock:
            self.gap = min(self.gap * 1.2, 2.0)


def fetch(symbol: str, page, first: str = FIRST, last: str = LAST, tries: int = 6, pause: float = 2.0) -> pd.DataFrame:
    """All days of [first, last]. ``page(symbol, day)`` returns (ok, rows up to ``day``); no rows = nothing older."""
    rows, day = {}, last
    while day >= first:
        for i in range(tries):
            ok, got = page(symbol, day)
            if ok:
                break
            time.sleep(pause * i)
        else:
            raise RuntimeError(f"{symbol}: no answer for {day}")
        got = [r for r in got if r.get("stck_bsop_date") and r["stck_bsop_date"] <= day]
        if not got:
            break
        rows |= {r["stck_bsop_date"]: {k: r.get(k) for k in KEEP} for r in got}
        oldest = datetime.strptime(min(r["stck_bsop_date"] for r in got), "%Y%m%d")
        day = (oldest - timedelta(days=1)).strftime("%Y%m%d")
    f = pd.DataFrame(rows.values(), columns=KEEP).sort_values("stck_bsop_date").reset_index(drop=True)
    return f[f["stck_bsop_date"] >= first].reset_index(drop=True)


def kis_page(pace: Pace):
    """The real source. Every thread shares one token."""
    import requests
    from dotenv import find_dotenv, load_dotenv

    from services.data_gateway.market_data_lake.providers.kis_wide_provider import (
        KISWideMarketDataProvider,
        _env_first,
    )

    load_dotenv(find_dotenv(usecwd=True), override=False, encoding="utf-8-sig")
    p = KISWideMarketDataProvider()
    key, secret = _env_first("KIS_APP_KEY", "KIS_APPKEY", "KIS_API_KEY", "APP_KEY"), _env_first("KIS_APP_SECRET", "KIS_APPSECRET", "KIS_API_SECRET", "APP_SECRET")
    if not key or not secret:
        raise SystemExit("no KIS key in the environment")
    head = {"authorization": f"Bearer {p._get_access_token(key, secret)}", "appkey": key, "appsecret": secret, "tr_id": TR, "custtype": "P"}
    local = threading.local()

    def page(symbol: str, day: str):
        if not hasattr(local, "s"):
            local.s = requests.Session()
        pace.wait()
        try:
            r = local.s.get(p._url(PATH), headers=head, timeout=30, params={
                "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol, "FID_INPUT_DATE_1": day, "FID_ORG_ADJ_PRC": "", "FID_ETC_CLS_CODE": ""})
            d = r.json()
        except (requests.RequestException, ValueError):
            return False, []
        if str(d.get("rt_cd")) != "0":
            if d.get("msg_cd") in RATE_WORDS:
                pace.slower()
            return False, []
        return True, d.get("output2") or []

    return page


def wanted(true_list: bool = False) -> list[tuple[str, str]]:
    """(symbol, last day asked for) of every stock that was a training member in some year."""
    import yaml

    from src.tchin.gl.data import load
    from src.tchin.gl.run import members

    cfg = yaml.safe_load(Path("configs/gl_chin.yaml").read_text(encoding="utf-8"))
    if true_list:
        from src.tchin.gl.run_full import CONFIG, full_base

        cfg = full_base(yaml.safe_load(CONFIG.read_text(encoding="utf-8")), cfg)
    d, _ = load(cfg)
    s, use = d.store, members(d, cfg)
    last = pd.Series(s.day).groupby(s.stock).max()
    return [(s.symbols[i], d.dates[last[i]].strftime("%Y%m%d")) for i in sorted(set(s.stock[use]))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--gap", type=float, default=0.12)
    ap.add_argument("--full", action="store_true", help="the stocks of configs/fd_full.yaml")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    listed = OUT / ("wanted_full.json" if a.full else "wanted.json")
    if not listed.exists():
        listed.write_text(json.dumps(wanted(a.full)), encoding="utf-8")
    todo = [(s, min(e, LAST)) for s, e in json.loads(listed.read_text(encoding="utf-8")) if not (OUT / f"{s}.parquet").exists()]
    pace, bad, t0, done = Pace(a.gap), [], time.monotonic(), 0
    page = kis_page(pace)
    calls = [0]

    def counted(s, d):
        calls[0] += 1
        return page(s, d)

    def one(job):
        try:
            f = fetch(job[0], counted, last=job[1])
        except RuntimeError as e:
            return job[0], str(e)
        tmp = OUT / f"{job[0]}.tmp"
        f.to_parquet(tmp)
        tmp.replace(OUT / f"{job[0]}.parquet")
        return job[0], len(f)

    print("to collect", len(todo), flush=True)
    with ThreadPoolExecutor(a.threads) as ex:
        for s, r in ex.map(one, todo[: a.probe] if a.probe else todo):
            done += 1
            if isinstance(r, str):
                bad.append(r)
            if a.probe or done % 20 == 0:
                print(done, s, r, "calls", calls[0], "gap", round(pace.gap, 3), round(time.monotonic() - t0), "s", flush=True)
    print("done", done, "failed", len(bad), bad[:5], round(time.monotonic() - t0), "s", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
