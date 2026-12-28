"""What OpenDART can give for five stocks: first dates, receipt dates, provisional results, corrections.

    python -m src.tchin.data.dart_check

A look at the data only: no model uses it. Nothing received after 2024-12-18 is requested.
The key is never printed; a request error shows only its type, because its text holds the address with the key.
"""
# REQ: SPEC-§1.2-01, SPEC-§1.2-02, PAPER-§2.2-02 (the receipt date decides when a value was known)
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import requests
from dotenv import load_dotenv

API = "https://opendart.fss.or.kr/api/"
END = "20241218"
STOCKS = {"005930": "삼성전자", "000660": "SK하이닉스", "005380": "현대차", "055550": "신한지주(금융)",
          "003450": "현대증권(상장폐지)"}
REPORTS = {"11013": "1분기", "11012": "반기", "11014": "3분기", "11011": "사업보고서"}
OUT = Path("experiments/dart_check")


def call(name: str, **params) -> requests.Response:
    time.sleep(0.15)
    try:
        r = requests.get(API + name, params={"crtfc_key": os.environ["DART_API_KEY"].strip(), **params}, timeout=30)
        r.raise_for_status()
        return r
    except requests.RequestException as e:
        raise SystemExit(f"{name}: request failed ({type(e).__name__})") from None


def filings(corp: str, kind: str) -> list[dict]:
    rows, page = [], 1
    while True:
        d = call("list.json", corp_code=corp, bgn_de="19990101", end_de=END, pblntf_ty=kind, last_reprt_at="N",
                 page_no=page, page_count=100).json()
        if d["status"] == "013":  # no data
            return rows
        if d["status"] != "000":
            raise SystemExit(f"list.json: status {d['status']} {d['message']}")
        rows += d["list"]
        if page >= int(d["total_page"]):
            return rows
        page += 1


def main() -> None:
    load_dotenv(override=False)
    if not os.getenv("DART_API_KEY", "").strip():
        raise SystemExit("DART_API_KEY is empty")
    body = call("corpCode.xml").content
    if not body.startswith(b"PK"):
        root = ElementTree.fromstring(body)
        raise SystemExit(f"key check failed: status {root.findtext('status')} {root.findtext('message')}")
    print("key works")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        root = ElementTree.fromstring(z.read(z.namelist()[0]))
    corps = {(c.findtext("stock_code") or "").strip(): (c.findtext("corp_code"), c.findtext("corp_name"))
             for c in root.iter("list")}
    corps.pop("", None)
    print("companies with a stock code", len(corps))
    result = {}
    for code, label in STOCKS.items():
        if code not in corps:
            result[code] = {"label": label, "found": False}
            print(code, label, "NOT FOUND by stock code")
            continue
        corp, name = corps[code]
        regular = [f for f in filings(corp, "A") if any(k in f["report_nm"] for k in ("분기보고서", "반기보고서", "사업보고서"))]
        early = [f for f in filings(corp, "I") if "잠정" in f["report_nm"] and "실적" in f["report_nm"]]
        fixed = [f for f in regular if "정정" in f["report_nm"]]
        dates = {f["rcept_no"]: f for f in regular}
        got, gone, corrected_values = [], [], []
        for year in range(2013, 2025):
            for rep, rep_name in REPORTS.items():
                if year == 2024 and rep == "11011":  # received in 2025
                    continue
                d = call("fnlttSinglAcntAll.json", corp_code=corp, bsns_year=year, reprt_code=rep, fs_div="CFS").json()
                if d["status"] not in ("000", "013"):
                    raise SystemExit(f"fnlttSinglAcntAll.json: status {d['status']} {d['message']}")
                if d["status"] == "013":
                    gone.append(f"{year} {rep_name}")
                    continue
                no = d["list"][0]["rcept_no"]
                got.append({"period": f"{year} {rep_name}", "rcept_no": no, "rcept_dt": no[:8], "accounts": len(d["list"]),
                            "late": no[:8] > END})
                if no[:8] > END or "정정" in dates.get(no, {}).get("report_nm", ""):
                    corrected_values.append(f"{year} {rep_name}")
        result[code] = {
            "label": label, "found": True, "dart_name": name,
            "regular_reports": len(regular), "regular_first": min((f["rcept_dt"] for f in regular), default=None),
            "corrections": len(fixed), "correction_examples": [(f["rcept_dt"], f["report_nm"]) for f in fixed[:5]],
            "provisional": len(early), "provisional_first": min((f["rcept_dt"] for f in early), default=None),
            "provisional_corrected": sum("정정" in f["report_nm"] for f in early),
            "statements": len(got), "statements_first": got[0]["period"] if got else None,
            "statements_missing_from_2015": [g for g in gone if g >= "2015"],
            "statements_only_as_corrected": corrected_values, "periods": got}
        print(code, json.dumps({k: v for k, v in result[code].items() if k != "periods"}, ensure_ascii=False))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"end": END, "stocks": result}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
