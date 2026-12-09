#!/usr/bin/env python3
"""E11: purged walk-forward on dataset v3 (50 rank feats) + market feats, H=3.
Template: train_wf7.py (E6 corrected). Only changes vs E6:
  - dataset v2 (35 rank feats) -> v3 (50 rank feats: +11 batch1 GLM +15 batch2 DeepSeek)
  - by_year2 -> by_year3, dataset_v2.parquet -> dataset_v3.parquet
  - OUT -> wf_e11_folds.jsonl, preds -> predE11_<year>.parquet (with thscode)
  - fold row additionally reports the p>=0.6 bucket (n, winXS, winA) so E11
    is directly comparable to the E6-corrected reference
    (XS top1% 55.4%; p>=0.6 bucket XS 59.1% / A 53.6%, n=65,092).
Purge rule (unchanged): a sample at date t has label window (t+1 .. t+H
trading days); core samples must satisfy window_end < cal_start; cal samples
must satisfy window_end < test_start. Boundaries enforced by trading-day
positions. No tuning on test folds: LightGBM params identical to E6.
Usage: train_wf11.py <H> [fold] | train_wf11.py <H> (driver)
"""
import json, os, subprocess, sys, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
H = int(sys.argv[1])
OUT = os.path.join(HERE, "wf_e11_folds.jsonl")
MAX_CORE = 1_200_000
MAX_CAL = 300_000
MKT = ["mkt_ret1", "mkt_breadth", "mkt_disp", "mkt_ret20", "mkt_ret60",
       "mkt_breadth20", "mkt_vol20", "mkt_turn_chg"]
LABELS = None
TPOS = None  # date -> trading-day position

def get_labels():
    global LABELS
    if LABELS is None:
        lh = pd.read_parquet(os.path.join(HERE, "data/labels_h.parquet"),
                             columns=["thscode", "date", f"retA{H}", f"labelA{H}"])
        lh["date"] = pd.to_datetime(lh["date"])
        LABELS = lh
    return LABELS

def get_tpos():
    global TPOS
    if TPOS is None:
        mkt = pd.read_parquet(os.path.join(HERE, "data/mkt_features.parquet"))
        days = sorted(pd.to_datetime(mkt["date"]).dt.date)
        TPOS = {d: i for i, d in enumerate(days)}
    return TPOS

def load_years(years, rank_feats, mkt):
    files = []
    for y in years:
        files += sorted(glob.glob(os.path.join(HERE, f"data/by_year3/y={y}/*.parquet")))
    if not files:
        return None
    df = pd.read_parquet(files, columns=["thscode", "date", "labelA", "retA"] + rank_feats)
    df["date"] = pd.to_datetime(df["date"])
    if H != 5:
        df = df.merge(get_labels(), on=["thscode", "date"], how="inner")
        df = df.rename(columns={f"retA{H}": "retH", f"labelA{H}": "labelH"})
    else:
        df["retH"] = df["retA"]; df["labelH"] = df["labelA"]
    df = df.merge(mkt, on="date", how="left")
    med = df.groupby("date")["retH"].transform("median")
    df["labelXS"] = (df["retH"] > med).astype(float)
    tpos = get_tpos()
    df["tpos"] = df["date"].dt.date.map(tpos)
    return df

def one(year):
    import pyarrow.parquet as pq
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score
    names = pq.ParquetFile(os.path.join(HERE, "data/dataset_v3.parquet")).schema.names
    RANK = [c for c in names if c.endswith("_r")]
    FEATS = RANK + MKT
    mkt = pd.read_parquet(os.path.join(HERE, "data/mkt_features.parquet"))
    mkt["date"] = pd.to_datetime(mkt["date"])
    mkt = mkt[["date"] + MKT]
    tpos = get_tpos()
    import datetime as dt
    cal_start_pos = tpos[dt.date(year - 1, 7, 1)] if dt.date(year - 1, 7, 1) in tpos else \
        min(p for d, p in tpos.items() if d >= dt.date(year - 1, 7, 1))
    test_start_pos = min(p for d, p in tpos.items() if d >= dt.date(year, 1, 1))
    rng = np.random.default_rng(42)
    core = load_years(range(2017, year), RANK, mkt)
    core = core[(core["date"] < f"{year-1}-07-01") & (core["tpos"] + H < cal_start_pos)]
    if len(core) > MAX_CORE:
        core = core.iloc[rng.choice(len(core), MAX_CORE, replace=False)]
    X_core = core[FEATS].to_numpy(np.float32); y_core = core["labelXS"].to_numpy()
    del core
    cal = load_years([year - 1], RANK, mkt)
    cal = cal[(cal["date"] >= f"{year-1}-07-01") & (cal["tpos"] + H < test_start_pos)]
    cal = cal.sort_values("date")
    if len(cal) > MAX_CAL:
        cal = cal.iloc[-MAX_CAL:]
    X_cal = cal[FEATS].to_numpy(np.float32); y_cal = cal["labelXS"].to_numpy()
    del cal
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                           subsample=0.8, colsample_bytree=0.8, min_child_samples=200,
                           n_jobs=4, verbose=-1, random_state=42)
    m.fit(X_core, y_core)
    del X_core, y_core
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(m.predict_proba(X_cal)[:, 1], y_cal)
    del X_cal, y_cal
    te = load_years([year], RANK, mkt)
    if te is None or len(te) == 0:
        return None
    p = iso.predict(m.predict_proba(te[FEATS].to_numpy(np.float32))[:, 1])
    t = pd.DataFrame({"thscode": te["thscode"].to_numpy(), "date": te["date"].to_numpy(),
                      "y": te["labelXS"].to_numpy(np.float32),
                      "yA": te["labelH"].to_numpy(np.float32), "p": p})
    del te
    t["rank_pct"] = t.groupby("date")["p"].rank(pct=True)
    row = {"fold": year, "n": int(len(t)), "auc": round(float(roc_auc_score(t["y"], t["p"])), 4),
           "baseXS": round(float(t["y"].mean()), 4), "baseA": round(float(t["yA"].mean()), 4)}
    for cov in (0.01, 0.02, 0.05, 0.10, 0.20):
        sel = t[t["rank_pct"] > 1 - cov]
        row[f"winXS@top{int(cov*100)}%"] = round(float(sel["y"].mean()), 4)
        row[f"winA@top{int(cov*100)}%"] = round(float(sel["yA"].mean()), 4)
    bk = t[t["p"] >= 0.6]
    row["p06_n"] = int(len(bk))
    row["p06_winXS"] = round(float(bk["y"].mean()), 4) if len(bk) else None
    row["p06_winA"] = round(float(bk["yA"].mean()), 4) if len(bk) else None
    t.to_parquet(os.path.join(HERE, f"predE11_{year}.parquet"))
    return row

def gate():
    """Leak gate (added 2026-12-08, registry/ + leak_guard.py): pre-flight
    leakage assertions, then a 'running' entry in the experiment registry.
    Raises on any failed assertion; driver() aborts without training."""
    import datetime as _dt
    import leak_guard
    leak_guard.preflight_e11(HERE, H, MKT)
    try:
        sys.path.insert(0, os.path.join(HERE, "registry"))
        import registry as _reg
        _reg.add_entry({
            "exp_id": "E11", "date": _dt.date.today().isoformat(),
            "script": "train_wf11.py", "dataset": "v3 (by_year3)",
            "features": "50 rank feats + 8 market feats (mkt_features, +8h-aligned)",
            "label": "XS cross-sectional excess (labelA in parallel)",
            "horizon": H,
            "params": {"model": "LightGBM", "n_estimators": 300, "learning_rate": 0.05,
                       "num_leaves": 63, "subsample": 0.8, "colsample_bytree": 0.8,
                       "min_child_samples": 200, "random_state": 42},
            "status": "running",
            "metrics": {"rel": None, "abs": None, "coverage": None, "n": None},
            "note": "Started via leak_guard gate. Baseline E6R: XS top1% 55.4%; "
                    "p>=0.6 bucket XS 59.1% / A 53.6% (n=65,092).",
        })
        print("E11 registry: running entry recorded", flush=True)
    except Exception as e:
        print("E11 registry note failed (non-fatal):", e, flush=True)

def finalize():
    """Registry finalize (added 2026-12-08): after all folds, replace the
    'running' entry with status done + pooled headline metrics. Non-fatal:
    a failed finalize must not fail the run (folds file is the record)."""
    try:
        import datetime as _dt
        rows = [json.loads(l) for l in open(OUT) if l.strip()]
        if not rows:
            print("E11 finalize: no fold rows; skip", flush=True)
            return
        def pooled(pct):
            n = sum(int(r["n"] * pct / 100) for r in rows)
            wx = sum(int(r["n"] * pct / 100) * r[f"winXS@top{pct}%"] for r in rows)
            wa = sum(int(r["n"] * pct / 100) * r[f"winA@top{pct}%"] for r in rows)
            return n, round(wx / n, 4), round(wa / n, 4)
        n1, x1, a1 = pooled(1)
        pn = sum(r["p06_n"] for r in rows)
        px = round(sum(r["p06_n"] * r["p06_winXS"] for r in rows) / pn, 4)
        pa = round(sum(r["p06_n"] * r["p06_winA"] for r in rows) / pn, 4)
        tot = sum(r["n"] for r in rows)
        sys.path.insert(0, os.path.join(HERE, "registry"))
        import registry as _reg
        _reg.add_entry({
            "exp_id": "E11", "date": _dt.date.today().isoformat(),
            "script": "train_wf11.py", "dataset": "v3 (by_year3)",
            "features": "50 rank feats + 8 market feats (mkt_features, +8h-aligned)",
            "label": "XS cross-sectional excess (labelA in parallel)",
            "horizon": H,
            "params": {"model": "LightGBM", "n_estimators": 300, "learning_rate": 0.05,
                       "num_leaves": 63, "subsample": 0.8, "colsample_bytree": 0.8,
                       "min_child_samples": 200, "random_state": 42},
            "status": "done",
            "metrics": {"rel": px, "abs": pa, "coverage": round(pn / tot, 4), "n": pn},
            "note": f"E11 done. Pooled XS top1% {x1} / A {a1} (n={n1}); "
                    f"p>=0.6 XS {px} / A {pa} (n={pn}, cov {pn / tot:.2%}). "
                    f"Baseline E6R: XS top1% 55.4%; p>=0.6 XS 59.1% / A 53.6% (n=65,092).",
        })
        print("E11 registry: done entry recorded", flush=True)
    except Exception as e:
        print("E11 registry finalize failed (non-fatal):", e, flush=True)

def driver():
    v3 = os.path.join(HERE, "data/dataset_v3.parquet")
    by3 = os.path.join(HERE, "data/by_year3")
    if not os.path.exists(v3) or os.path.getsize(v3) < 10_000_000 or not os.path.isdir(by3):
        print("E11 BLOCKED: data/dataset_v3.parquet missing/empty or by_year3 missing (build5 not done); exit without running", flush=True)
        return
    try:
        gate()
    except Exception as e:
        print(f"E11 GATE FAIL: {type(e).__name__}: {e}; exit without running", flush=True)
        return
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            done.add(json.loads(line)["fold"])
    for year in (2022, 2023, 2024, 2025, 2026):
        if year in done:
            print("skip", year, flush=True)
            continue
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), str(H), str(year)]).returncode
        print("fold rc", year, rc, flush=True)
    finalize()
    print(f"E11 H{H} DRIVER DONE")

if __name__ == "__main__":
    if len(sys.argv) == 3:
        row = one(int(sys.argv[2]))
        if row:
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("FOLD OK", row, flush=True)
    else:
        driver()
