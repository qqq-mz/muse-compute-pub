#!/usr/bin/env python3
"""P3 pre-registered stacking analysis (P3_prereg.md, frozen 2026-12-07).
Runs ONCE. All cells reported; thresholds frozen; no tuning after seeing
results. Cells whose E10 layer is unavailable (2026 fold missing) are
reported on 2022-2025 only and flagged.
Tradable: dataset build already filtered entry-day limit-up (tradable=true
for every prediction row), so untradable share is 0% by construction;
holding-period suspension / exit limit-down risk is NOT captured and is
disclosed in the report.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
YEARS = [2022, 2023, 2024, 2025, 2026]

mkt = pd.read_parquet(os.path.join(HERE, "data/mkt_features.parquet"),
                      columns=["date", "mkt_breadth20"])
mkt["date"] = pd.to_datetime(mkt["date"])
mktdir = pd.read_parquet(os.path.join(HERE, "pred_mktdir.parquet"),
                         columns=["date", "p_up"])
mktdir["date"] = pd.to_datetime(mktdir["date"])

frames = []
for y in YEARS:
    t = pd.read_parquet(os.path.join(HERE, f"predE11_{y}.parquet"))
    t["date"] = pd.to_datetime(t["date"])
    t["year"] = y
    e10f = os.path.join(HERE, f"predE10_{y}.parquet")
    if os.path.exists(e10f):
        e = pd.read_parquet(e10f, columns=["thscode", "date", "p"])
        e["date"] = pd.to_datetime(e["date"])
        e = e.rename(columns={"p": "p_e10"})
        med = e.groupby("date")["p_e10"].transform("median")
        e["e10_ok"] = e["p_e10"] >= med
        t = t.merge(e[["thscode", "date", "e10_ok"]],
                    on=["thscode", "date"], how="left")
    else:
        t["e10_ok"] = np.nan
    frames.append(t)
df = pd.concat(frames, ignore_index=True)
df = df.merge(mkt.rename(columns={"mkt_breadth20": "b20"}), on="date", how="left")
df = df.merge(mktdir, on="date", how="left")
assert df["b20"].notna().all(), "breadth20 merge incomplete"
assert df["p_up"].notna().all(), "mktdir merge incomplete (test years must be covered)"

TOTAL_N = len(df)
TOTAL_DAYS = df["date"].nunique()

def cell_stats(mask, name):
    sub = df[mask]
    days = sub["date"].nunique()
    per_year = {}
    for y, g in sub.groupby("year"):
        per_year[int(y)] = {"n": int(len(g)), "XS": float(g["y"].mean()),
                            "A": float(g["yA"].mean())}
    return {"cell": name, "n": int(len(sub)),
            "XS": float(sub["y"].mean()) if len(sub) else None,
            "A": float(sub["yA"].mean()) if len(sub) else None,
            "coverage": float(len(sub) / TOTAL_N),
            "signal_days": int(days), "signal_day_share": float(days / TOTAL_DAYS),
            "untradable_share": 0.0,
            "per_year": per_year}

p06 = df["p"] >= 0.6
b = df["b20"] > 0.5
up = df["p_up"] >= 0.5
e10 = df["e10_ok"] == True  # NaN (2026) -> False; flagged below

cells = [
    cell_stats(p06 & b & up, "PRIMARY p>=0.6 x b20>0.5 x p_up>=0.5"),
    cell_stats(p06, "S1 p>=0.6"),
    cell_stats(p06 & b, "S2 p>=0.6 x b20>0.5"),
    cell_stats(p06 & up, "S3 p>=0.6 x p_up>=0.5"),
    cell_stats(p06 & e10, "S4 p>=0.6 x E10filter (2022-2025 only)"),
    cell_stats(p06 & b & e10, "S5 p>=0.6 x b20>0.5 x E10filter (2022-2025 only)"),
]
for thr, nm in [(0.99, "top1%"), (0.98, "top2%")]:
    r = df["rank_pct"] > thr
    cells.append(cell_stats(r, f"S6 {nm}"))
    cells.append(cell_stats(r & b, f"S6 {nm} x b20>0.5"))
    cells.append(cell_stats(r & up, f"S6 {nm} x p_up>=0.5"))
    cells.append(cell_stats(r & b & up, f"S6 {nm} x b20>0.5 x p_up>=0.5"))

out = {"total_n": int(TOTAL_N), "total_days": int(TOTAL_DAYS), "cells": cells,
       "notes": ["E10 cells cover 2022-2025 (2026 E10 fold missing/OOM, not rerun).",
                 "untradable_share=0 by construction (entry limit-up filtered at dataset build); holding-period suspension/exit limit-down not captured.",
                 "Baseline E6-corrected p>=0.6: XS 59.1% / A 53.6% (n=65,092); GLM audit band [53%,58%]."]}
with open(os.path.join(HERE, "p3_results.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
for c in cells:
    print(f"{c['cell']}: n={c['n']} XS={c['XS']} A={c['A']} cov={c['coverage']:.4f} days={c['signal_days']}", flush=True)
prim = cells[0]
if prim["n"] < 2000 or prim["signal_days"] < 100:
    print("P3 PRIMARY VERDICT: SAMPLE TOO SMALL - NOT CREDIBLE", flush=True)
else:
    print(f"P3 PRIMARY VERDICT: XS={prim['XS']:.4f} A={prim['A']:.4f} n={prim['n']} days={prim['signal_days']}", flush=True)
print("P3 DONE", flush=True)
