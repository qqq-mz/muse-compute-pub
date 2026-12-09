#!/usr/bin/env python3
"""P4: train the FROZEN final model (v1.2) on all data in dataset v3 (last date
2026-11-20; labels need 10 forward trading days, daily_k ends 2026-12-04)
and save the artifact for forward paper tracking. Pre-registered in P4_prereg.md
§1 (v1), §8 (P4b decision: v1.1 refreeze) and §9 (P4b re-open: v1.2).

- Stock model: LightGBM, E11-identical params, 50 rank + 8 market feats, H=3.
  core: date < 2025-07-01 and tpos+H < cal_start_pos (2025-07-01), max 1.2M (seed 42).
  cal:  2025-07-01..2025-12-31 (strong regime only), last 300k rows by date
        (E11 2026-fold recipe: train_wf7.py cal = prior-year H2, last-MAX_CAL,
        with the E11 guard tpos+H < test_start_pos (2026-01-01) -- the guard
        was MISSING in the first v1.2 draft (it used tpos+H <= tpos(2026-12-04),
        which let Dec 29-31 rows in); fixed 2026-12-08 after legion review
        (p4v12_review, verified against code: 3 extra trading days).
        Fully out-of-sample vs core (same guard as v1.1).
  Isotonic calibration on cal. Model is frozen after this run: no retraining
  during the tracking window.
  P4b re-open rationale (§9): v1.1's cross-regime uniform cal (2025-07..2026-11)
  diluted the Isotonic top steps -- 120d diagnostic (run 47962011143):
  pooled p>=0.6 rate 0.012% (71/584,752), no month above 0.031%, p_max stuck
  at 0.5448 on 111/120 days, only 2 rows ever at iso_top=1.0. Pre-registered
  verdict: structural (b), not regime (a) -> v1.2 calibration redesign.
  v1.2 reproduces the exact E11 recipe that produced P3's p>=0.6 bucket
  (E11 2026 fold: cal 2025H2, pooled p>=0.6 0.68% on 2026 test). Cost recorded:
  cal is ~1 year stale vs tracking start (Dec 2026); p may be overconfident
  if the regime has weakened. The forward track itself arbitrates this --
  its verdict is the day block-bootstrap CI on REALIZED win rate, not the
  calibrated p. Everything else (params, gates, H, mktdir) unchanged.
- Market-direction model: E9-identical LightGBM, trained on all days with
  non-null mkt_fwd3 (through 2026-12-01). Outputs p_up for the gate.
- Dry run: load the frozen model from disk and predict the LAST in-frame
  date's cross-section (2026-11-20; dynamic). Plumbing / distribution /
  gate-count sanity check only -- a single day scores nothing (and it is a
  weak day: v1.1 dry run showed p>=0.6 = 0 there). Also reports the Isotonic
  top step (acceptance: >= 0.6). NOTE v1.2: the dry-run date is now OUTSIDE
  the cal window (cal ends 2025-12-31), so its p distribution is an honest
  out-of-sample read -- still plumbing only, one day proves nothing.
- Memory gate: refuse to start when available memory < floor (default 1500MB);
  pass --allow-low-mem to override (not for production use).
Outputs: p4_model_v1.2.pkl, p4_model_manifest_v1.2.json, p4_dryrun_<yyyymmdd>.json,
predP4_dryrun_<yyyymmdd>.parquet (in CWD). Prints P4_TRAIN DONE on success.
Usage: p4_train_final.py [--mem-floor-mb N] [--allow-low-mem]
"""
import argparse, hashlib, json, os, pickle, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
H = 3
MAX_CORE = 1_200_000
MAX_CAL = 300_000
CORE_CUT = "2025-07-01"   # P4b v1.1/v1.2: core ends here so cal (from here on) is fully OOS.
CAL_START = CORE_CUT      # cal window start = core cutoff (no overlap: cal must be OOS).
CAL_END = "2025-12-31"   # v1.2: E11 2026-fold recipe -- cal = prior-year H2 only
                          # (strong regime). v1.1's cross-regime cal to 2026-11-20
                          # diluted the Isotonic top steps (120d pooled p>=0.6
                          # 0.012% vs E11 2026 fold 0.68%); see P4_prereg.md §9.
# NOTE (2026-12-08, found from failed run 47926673404): dataset v3's last
# date is 2026-11-20, NOT 2026-12-04. The COPY WHERE clause in
# build_dataset5_resume.py requires labelA/labelB non-null, and those labels
# need 10 forward trading days (11-20 + 10 trading days = 12-04, the last
# daily_k date). Verified: predE11_2026.parquet spans 2026-01-05..2026-11-20.
# daily_k / mkt_features / labels_h(retA3) still end 2026-12-04 / 12-01.
# The dry-run date is therefore taken dynamically as the max date present
# in the loaded 2026 frame (2026-11-20), NOT hardcoded 2026-12-04.
# Consequence: the dry run is a plumbing/distribution check only (the date
# lies inside the calibration window) -- it scores nothing.
MKT = ["mkt_ret1", "mkt_breadth", "mkt_disp", "mkt_ret20", "mkt_ret60",
       "mkt_breadth20", "mkt_vol20", "mkt_turn_chg"]
MODEL_FILE = os.path.join(HERE, "p4_model_v1.2.pkl")
MANIFEST_FILE = os.path.join(HERE, "p4_model_manifest_v1.2.json")
# dry-run output filename is built dynamically from the dry-run date (see main)

LABELS = None
TPOS = None

def mem_available_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        return -1
    return -1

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
    import glob
    files = []
    for y in years:
        files += sorted(glob.glob(os.path.join(HERE, f"data/by_year3/y={y}/*.parquet")))
    if not files:
        return None
    df = pd.read_parquet(files, columns=["thscode", "date", "labelA", "retA"] + rank_feats)
    df["date"] = pd.to_datetime(df["date"])
    df = df.merge(get_labels(), on=["thscode", "date"], how="inner")
    df = df.rename(columns={f"retA{H}": "retH", f"labelA{H}": "labelH"})
    df = df.merge(mkt, on="date", how="left")
    med = df.groupby("date")["retH"].transform("median")
    df["labelXS"] = (df["retH"] > med).astype(float)
    tpos = get_tpos()
    df["tpos"] = df["date"].dt.date.map(tpos)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem-floor-mb", type=int, default=1500)
    ap.add_argument("--allow-low-mem", action="store_true")
    args = ap.parse_args()
    avail = mem_available_mb()
    print(f"P4 mem available: {avail} MB (floor {args.mem_floor_mb})", flush=True)
    if avail >= 0 and avail < args.mem_floor_mb and not args.allow_low_mem:
        print("P4 REFUSED: available memory below floor; exit 2", flush=True)
        return 2
    import pyarrow.parquet as pq
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    v3 = os.path.join(HERE, "data/dataset_v3.parquet")
    by3 = os.path.join(HERE, "data/by_year3")
    if not os.path.exists(v3) or os.path.getsize(v3) < 10_000_000 or not os.path.isdir(by3):
        print("P4 BLOCKED: dataset_v3.parquet missing/empty or by_year3 missing", flush=True)
        return 2
    names = pq.ParquetFile(v3).schema.names
    RANK = [c for c in names if c.endswith("_r")]
    assert len(RANK) == 50, f"expected 50 rank feats, got {len(RANK)}"
    FEATS = RANK + MKT
    mkt = pd.read_parquet(os.path.join(HERE, "data/mkt_features.parquet"))
    mkt["date"] = pd.to_datetime(mkt["date"])
    mkt_sub = mkt[["date"] + MKT]
    tpos = get_tpos()
    import datetime as dt
    core_cut_date = dt.date.fromisoformat(CORE_CUT)
    cal_start_pos = tpos[core_cut_date]
    rng = np.random.default_rng(42)

    print("P4 loading core (2017..2025H1)...", flush=True)
    core = load_years(range(2017, 2026), RANK, mkt_sub)
    core = core[(core["date"] < CORE_CUT) & (core["tpos"] + H < cal_start_pos)]
    n_core_raw = len(core)
    if len(core) > MAX_CORE:
        core = core.iloc[rng.choice(len(core), MAX_CORE, replace=False)]
    n_core_used = len(core)
    print(f"P4 core raw {n_core_raw} -> used {n_core_used}", flush=True)
    X_core = core[FEATS].to_numpy(np.float32); y_core = core["labelXS"].to_numpy()
    del core
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                           subsample=0.8, colsample_bytree=0.8, min_child_samples=200,
                           n_jobs=4, verbose=-1, random_state=42)
    m.fit(X_core, y_core)
    del X_core, y_core
    print("P4 stock model fitted", flush=True)

    print("P4 loading cal (2025H2, E11 2026-fold recipe)...", flush=True)
    cal = load_years([2025], RANK, mkt_sub)
    # E11 guard (train_wf7.py): cal labels must end BEFORE the test year starts.
    # The first v1.2 draft used tpos+H <= tpos(2026-12-04) here, which is
    # non-binding for Dec-2025 rows and let 2025-12-29..31 in (their 3-day
    # labels run into Jan 2026 = E11 test period). Fixed 2026-12-08 after
    # legion review p4v12_review (verified: E11 last cal date is 2025-12-26).
    test_start_pos = min(p for d, p in tpos.items() if d >= dt.date(2026, 1, 1))
    cal = cal[(cal["date"] >= CAL_START) & (cal["date"] <= CAL_END) &
              (cal["tpos"] + H < test_start_pos)]
    cal = cal.sort_values("date")
    n_cal_raw = len(cal)
    cal_min = cal["date"].min().date().isoformat()
    cal_max = cal["date"].max().date().isoformat()
    if len(cal) > MAX_CAL:
        # E11-style: LAST 300k rows by date (most recent strong-regime rows),
        # NOT uniform random (v1.1's uniform mix across regimes diluted the
        # Isotonic top steps; see P4_prereg.md §9).
        cal = cal.iloc[-MAX_CAL:]
    n_cal_used = len(cal)
    print(f"P4 cal raw {n_cal_raw} -> used {n_cal_used} "
          f"({cal['date'].min().date()}..{cal['date'].max().date()})", flush=True)
    X_cal = cal[FEATS].to_numpy(np.float32); y_cal = cal["labelXS"].to_numpy()
    del cal
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(m.predict_proba(X_cal)[:, 1], y_cal)
    del X_cal, y_cal
    iso_top = float(iso.y_thresholds_.max())
    print(f"P4 isotonic calibration fitted, top step = {iso_top:.4f} "
          f"(acceptance for v1.2 freeze: >= 0.6000)", flush=True)

    # ---- market-direction final model (E9 params, all labelled days) ----
    mm = mkt.dropna(subset=MKT + ["mkt_fwd3"]).copy()
    mm["y_up"] = (mm["mkt_fwd3"] > 0).astype(float)
    mkt_clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.04, num_leaves=15,
                                 subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
                                 n_jobs=4, verbose=-1, random_state=42)
    mkt_clf.fit(mm[MKT].to_numpy(np.float32), mm["y_up"].to_numpy())
    print(f"P4 mktdir fitted on {len(mm)} days "
          f"({mm['date'].min().date()}..{mm['date'].max().date()})", flush=True)

    payload = {"version": "p4_model_v1.2", "model": m, "iso": iso, "mktdir": mkt_clf,
               "features": FEATS, "rank_feats": RANK, "mkt_feats": MKT, "H": H,
               "core_cut": CORE_CUT, "cal_start": CAL_START, "cal_end": CAL_END, "data_cut": CAL_END,
               "iso_top": iso_top,
               "params": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63,
                          "subsample": 0.8, "colsample_bytree": 0.8,
                          "min_child_samples": 200, "random_state": 42},
               "n_core": int(n_core_raw), "n_core_used": int(n_core_used),
               "n_cal_raw": int(n_cal_raw), "n_cal_used": int(n_cal_used),
               "cal_range": [cal_min, cal_max], "n_mktdir_days": int(len(mm))}
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    sha = hashlib.sha256(open(MODEL_FILE, "rb").read()).hexdigest()
    manifest = {"version": "p4_model_v1.2", "file": "p4_model_v1.2.pkl", "sha256": sha,
                "size_bytes": os.path.getsize(MODEL_FILE),
                "features": FEATS, "H": H, "core_cut": CORE_CUT,
                "cal_start": CAL_START, "cal_end": CAL_END,
                "data_cut": CAL_END, "cal_range": [cal_min, cal_max],
                "iso_top": iso_top,
                "n_core_raw": int(n_core_raw),
                "n_core_used": int(n_core_used),
                "n_cal_raw": int(n_cal_raw), "n_cal_used": int(n_cal_used),
                "n_mktdir_days": int(len(mm)),
                "params": payload["params"],
                "note": "Frozen final model v1.2 for P4 forward paper tracking (P4b "
                        "re-open, P4_prereg.md §9). Core < 2025-07-01; cal 2025-07-01.."
                        "2025-12-31, last 300k by date (E11 2026-fold recipe), fully "
                        "out-of-sample vs core. v1.1 superseded (cross-regime uniform "
                        "cal diluted Isotonic top steps: 120d pooled p>=0.6 0.012%). "
                        "Caveat: cal is ~1y stale vs tracking start; forward track "
                        "arbitrates via realized win-rate CI. Dataset v3 last date is "
                        "2026-11-20 (labels need 10 fwd trading days); daily_k ends "
                        "2026-12-04. Do not retrain during the tracking window."}
    with open(MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(f"P4 model saved {MODEL_FILE} sha256={sha[:16]}...", flush=True)

    # ---- dry run: reload from disk, predict the LAST in-frame date's
    # cross-section (dynamic: dataset v3 ends 2026-11-20). Plumbing /
    # distribution check only -- one day scores nothing. v1.2: the date is
    # OUTSIDE the cal window (cal ends 2025-12-31), so the p distribution
    # is an honest OOS read, still plumbing only. ----
    with open(MODEL_FILE, "rb") as f:
        art = pickle.load(f)
    assert art["version"] == "p4_model_v1.2" and len(art["features"]) == 58
    te = load_years([2026], RANK, mkt_sub)
    dry_date = te["date"].max()
    dry_date_str = dry_date.date().isoformat()
    print(f"P4 dry-run date (max in-frame): {dry_date_str}", flush=True)
    te = te[te["date"] == dry_date]
    assert len(te) > 1000, f"dry-run cross-section too small: {len(te)}"
    p_raw = art["model"].predict_proba(te[FEATS].to_numpy(np.float32))[:, 1]
    p = art["iso"].predict(p_raw)
    t = pd.DataFrame({"thscode": te["thscode"].to_numpy(), "date": te["date"].to_numpy(),
                      "p": p})
    t["rank_pct"] = t.groupby("date")["p"].rank(pct=True)
    b20 = float(mkt.loc[mkt["date"] == dry_date, "mkt_breadth20"].iloc[0])
    p_up = float(art["mktdir"].predict_proba(
        mkt.loc[mkt["date"] == dry_date, MKT].to_numpy(np.float32))[:, 1][0])
    prim = t[(t["p"] >= 0.6) & (b20 > 0.5) & (p_up >= 0.5)]
    s3 = t[(t["p"] >= 0.6) & (p_up >= 0.5)]
    s1 = t[t["p"] >= 0.6]
    dry = {"date": dry_date_str, "n": int(len(t)),
           "p_mean": round(float(t["p"].mean()), 4),
           "p_median": round(float(t["p"].median()), 4),
           "p_ge_0.6": int(len(s1)), "top1pct_n": int((t["rank_pct"] > 0.99).sum()),
           "iso_top": round(float(art["iso"].y_thresholds_.max()), 4),
           "b20": round(b20, 4), "p_up": round(p_up, 4),
           "PRIMARY_n": int(len(prim)), "S3_n": int(len(s3)),
           "gates_pass": bool(b20 > 0.5 and p_up >= 0.5),
           "note": "plumbing check only; one day scores nothing (v1.2: dry-run "
                   "date is outside the cal window, honest OOS read)"}
    t.to_parquet(os.path.join(HERE, f"predP4_dryrun_{dry_date_str.replace('-', '')}.parquet"))
    dryrun_file = os.path.join(HERE, f"p4_dryrun_{dry_date_str.replace('-', '')}.json")
    with open(dryrun_file, "w") as f:
        json.dump(dry, f, indent=1, ensure_ascii=False)
    print("P4 DRYRUN", json.dumps(dry, ensure_ascii=False), flush=True)
    print("P4_TRAIN DONE", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
