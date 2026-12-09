#!/usr/bin/env python3
"""P4 emit check for the FROZEN model (v1.1/v1.2; P4b acceptance gate,
P4_prereg.md §8/§9): does the frozen model actually emit p>=0.6 on real
in-frame days?

Scores the LAST 30 in-frame trading days (2026-10-09..2026-11-20 approx) with
the frozen model + Isotonic calibrator + mktdir gate model, and reports
per-day p>=0.6 / PRIMARY / S3 counts plus the pooled emission rate.

PLUMBING CHECK ONLY: these counts say NOTHING about win rate or forward
performance. They only answer: can the calibrated model reach the
pre-registered p>=0.6 threshold on ordinary days? (v1's defect was iso_top
0.5769, i.e. structurally never; v1.1's iso_top is 1.0, but the 30d pooled
rate was 0.023% and the 120d diagnostic 0.012% -- structural, P4b re-opened.)
NOTE v1.2: scored days (2026-10..11) are OUTSIDE the v1.2 cal window
(2025H2), so emission counts are an honest out-of-sample read; for v1.1
they were inside the cal window. Either way: emission only, no win rate.

Acceptance: P4_EMIT_OK iff iso_top >= 0.6 AND pooled p>=0.6 rate >= 0.1%
AND at least 5 of the scored days have p>=0.6 > 0. If it fails, the model is
NOT frozen and P4b is re-opened (do not write step B on a model that
effectively never signals).

Outputs: p4_emit_check.json (in CWD). Prints P4_EMIT_OK / P4_EMIT_FAIL.
Usage: p4_emit_check.py [--model PATH] [--manifest PATH] [--days N] [--out NAME] [--mem-floor-mb N]
       [--allow-low-mem]
Runs on the Actions worker (needs dataset v3 built: data/by_year3 +
data/mkt_features.parquet). Do NOT run locally: local by_year3 is absent.
--out names the JSON report written in CWD (default p4_emit_check.json);
the 120-day diagnostic run uses p4_emit_check_120d.json so it never
overwrites the 30-day §8 gate artifact.
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MKT = ["mkt_ret1", "mkt_breadth", "mkt_disp", "mkt_ret20", "mkt_ret60",
       "mkt_breadth20", "mkt_vol20", "mkt_turn_chg"]
THRESH = 0.6
MIN_RATE = 0.001   # pooled p>=0.6 rate must be >= 0.1% (E11 pooled was 1.33%)
MIN_DAYS = 5       # at least 5 of the scored days must have p>=0.6 > 0


def mem_available_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        return -1
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "p4_model_v1.1.pkl"))
    ap.add_argument("--manifest", default=os.path.join(HERE, "p4_model_manifest.json"))
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default="p4_emit_check.json")
    ap.add_argument("--mem-floor-mb", type=int, default=1500)
    ap.add_argument("--allow-low-mem", action="store_true")
    args = ap.parse_args()
    avail = mem_available_mb()
    print(f"P4-EMIT mem available: {avail} MB (floor {args.mem_floor_mb})", flush=True)
    if avail >= 0 and avail < args.mem_floor_mb and not args.allow_low_mem:
        print("P4-EMIT REFUSED: available memory below floor; exit 2", flush=True)
        return 2
    import pickle
    import numpy as np, pandas as pd

    by3 = os.path.join(HERE, "data/by_year3")
    mkt_path = os.path.join(HERE, "data/mkt_features.parquet")
    if not os.path.exists(args.model) or not os.path.isdir(by3) \
            or not os.path.exists(mkt_path):
        print("P4-EMIT BLOCKED: model / by_year3 / mkt_features missing", flush=True)
        return 2
    # model integrity: sha must match the frozen manifest
    if os.path.exists(args.manifest):
        man = json.load(open(args.manifest))
        sha = hashlib.sha256(open(args.model, "rb").read()).hexdigest()
        print(f"P4-EMIT model sha256={sha[:16]}... manifest={man['sha256'][:16]}...",
              flush=True)
        if sha != man["sha256"]:
            print("P4-EMIT BLOCKED: model sha mismatch vs manifest; exit 2", flush=True)
            return 2
    with open(args.model, "rb") as f:
        art = pickle.load(f)
    assert art["version"] in ("p4_model_v1.1", "p4_model_v1.2"), art["version"]
    model_ver = art["version"]
    FEATS = art["features"]
    RANK = art["rank_feats"]
    assert len(FEATS) == 58 and len(RANK) == 50, (len(FEATS), len(RANK))
    iso_top = float(art["iso"].y_thresholds_.max())
    n_steps = int(len(art["iso"].y_thresholds_))
    print(f"P4-EMIT model {model_ver} loaded, iso_top={iso_top:.4f}, iso steps={n_steps}",
          flush=True)

    import glob
    mkt = pd.read_parquet(mkt_path)
    mkt["date"] = pd.to_datetime(mkt["date"])
    files = sorted(glob.glob(os.path.join(by3, "y=2026/*.parquet")))
    if not files:
        print("P4-EMIT BLOCKED: no y=2026 partition", flush=True)
        return 2
    df = pd.read_parquet(files, columns=["thscode", "date"] + RANK)
    df["date"] = pd.to_datetime(df["date"])
    dates = sorted(df["date"].unique())
    days = dates[-args.days:]
    print(f"P4-EMIT scoring {len(days)} days: "
          f"{pd.Timestamp(days[0]).date()}..{pd.Timestamp(days[-1]).date()}", flush=True)
    df = df[df["date"].isin(days)]
    df = df.merge(mkt[["date"] + MKT], on="date", how="left")
    assert df[MKT].notna().all().all(), "mkt features missing for scored days"
    print(f"P4-EMIT rows scored: {len(df)}", flush=True)

    p_raw = art["model"].predict_proba(df[FEATS].to_numpy(np.float32))[:, 1]
    p = art["iso"].predict(p_raw)
    df["p"] = p
    df["p_ge"] = (df["p"] >= THRESH).astype(int)
    # per-day gates
    mkt_idx = mkt.set_index("date")
    per_day = []
    for d in days:
        sub = df[df["date"] == d]
        mrow = mkt_idx.loc[d]
        b20 = float(mrow["mkt_breadth20"])
        p_up = float(art["mktdir"].predict_proba(
            mrow[MKT].to_numpy(np.float32).reshape(1, -1))[:, 1][0])
        n_ge = int(sub["p_ge"].sum())
        prim = int(((sub["p"] >= THRESH) & (b20 > 0.5) & (p_up >= 0.5)).sum())
        s3 = int(((sub["p"] >= THRESH) & (p_up >= 0.5)).sum())
        per_day.append({"date": pd.Timestamp(d).date().isoformat(),
                        "n": int(len(sub)), "p_ge_0.6": n_ge,
                        "p_max": round(float(sub["p"].max()), 4),
                        "p_mean": round(float(sub["p"].mean()), 4),
                        "b20": round(b20, 4), "p_up": round(p_up, 4),
                        "PRIMARY_n": prim, "S3_n": s3})
    pooled_n = int(len(df))
    pooled_ge = int(df["p_ge"].sum())
    pooled_rate = pooled_ge / pooled_n if pooled_n else 0.0
    top_rows = int((df["p"] >= iso_top - 1e-9).sum()) if iso_top > 0 else 0
    days_with_ge = sum(1 for r in per_day if r["p_ge_0.6"] > 0)
    days_prim = sum(1 for r in per_day if r["PRIMARY_n"] > 0)
    days_s3 = sum(1 for r in per_day if r["S3_n"] > 0)
    ok = bool(iso_top >= THRESH and pooled_rate >= MIN_RATE
              and days_with_ge >= MIN_DAYS)
    out = {"model": model_ver, "iso_top": round(iso_top, 4),
           "iso_steps": n_steps, "days_scored": len(days),
           "first_date": per_day[0]["date"], "last_date": per_day[-1]["date"],
           "pooled_n": pooled_n, "pooled_p_ge_0.6": pooled_ge,
           "pooled_rate": round(pooled_rate, 5),
           "rows_at_iso_top": top_rows,
           "days_with_p_ge_0.6": days_with_ge,
           "days_with_PRIMARY": days_prim, "days_with_S3": days_s3,
           "per_day": per_day,
           "verdict": "P4_EMIT_OK" if ok else "P4_EMIT_FAIL",
           "note": "Plumbing/emission check only; counts say nothing about "
                   "win rate or forward performance. v1.2: scored days are "
                   "outside the cal window (2025H2), honest OOS emission read."}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("P4-EMIT", json.dumps({k: v for k, v in out.items() if k != "per_day"},
                                ensure_ascii=False), flush=True)
    for r in per_day:
        print(f"P4-EMIT DAY {r['date']} n={r['n']} p>=0.6={r['p_ge_0.6']} "
              f"p_max={r['p_max']} b20={r['b20']} p_up={r['p_up']} "
              f"PRIMARY={r['PRIMARY_n']} S3={r['S3_n']}", flush=True)
    print("P4_EMIT_OK" if ok else "P4_EMIT_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
