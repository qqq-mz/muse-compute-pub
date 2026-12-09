#!/usr/bin/env python3
"""CPCV + selection-aware permutation correction (step 3, protocol cpcv_design.md v2).

Corrects the selection bias in the reported high-probability bucket
(E6-corrected reference: p>=0.6 bucket XS 59.1% / A 53.6%, n=65,092).
Runs ONCE on the frozen protocol; produces no new signals, tunes no threshold.

Method A: CPCV -- 10 half-year groups, leave k=2 out -> 45 paths. On each path
  S picks the argmax-XS candidate on the (purged) in-sample groups and is
  evaluated on the (purged) held-out groups. Double-sided purge: held-out
  samples whose label window (t+1..t+H) crosses a group boundary are dropped;
  in-sample samples within 60 trading days before a held-out group start are
  dropped (covers the 60-day feature lookback + H=3 label window).
  Intervals: day-block bootstrap (H=3 labels correlate adjacent days).
Method B: selection-aware permutation -- within each date, the (y, yA) pairs
  are permuted across stocks (equivalently: per-date multivariate
  hypergeometric draws of winners into candidate-membership atoms, which is
  exactly the same distribution and preserves the joint structure across
  candidates). B=5000, seed 20261208. Each permutation recomputes all
  candidates and takes S = max, so the null already contains the max-picking
  step. Candidate-specific correction: bias = E[null max] - base rate;
  corrected point = observed - bias; corrected interval = day-block bootstrap
  CI of the observed value shifted by bias. p-value is existence evidence only.

Candidate set K=14 (frozen, cpcv_design.md v2):
  1 top1%  2 top2%  3 top5%  4 p>=0.5  5 p>=0.6  6 p>=0.7  7 p>=0.75
  8 top2% x breadth20>0.5  9 top2% x breadth20>0.55  10 p>=0.6 x breadth20>0.5
  11 four-model top5% strict intersection  12 11 x breadth20>0.5
  13 top1% x breadth20>0.5  14 p>=0.6 x ret60>0
Candidates 11/12 need --ensemble P1,P2,P3,P4 (pred-file prefixes whose files
carry thscode + rank_pct). The four-model composition of the original E8
analysis is not recoverable from any saved script (E8 was ad-hoc; its files
are void as leak-contaminated), and no sibling v3 models exist, so for a
single-model correction use --skip-ensemble: the run proceeds with K=12 and
the report discloses the reduction and its direction (dropping two candidates
can only lower the null max, so the K=12 correction is a LOWER BOUND on the
full K=14 correction). Without --ensemble and without --skip-ensemble the
script refuses to run rather than silently changing K.

Inputs: pred<prefix>_<year>.parquet with thscode, date, y (labelXS), yA
  (labelH), p, rank_pct; data/mkt_features.parquet (mkt_breadth20);
  data/by_year2/y=<year>/data_0.parquet (ret60, for candidate 14).
Pilot: --pred-prefix predE6H3 runs the same machinery on the E6-corrected
  predictions (thscode present). Pilot output is labelled PILOT and is not
  the main conclusion; the formal run uses E11 predictions.

Usage:
  cpcv_correct.py --pred-prefix predE11 [--years 2022,2023,2024,2025,2026]
      [--ensemble A,B,C,D | --skip-ensemble] [--b-perm 5000] [--b-boot 2000]
      [--mem-floor-mb 2000] [--report cpcv_e11_results.md]
"""
import argparse, itertools, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
H_DEFAULT = 3
PERM_SEED = 20261208
BOOT_SEED = 20261209
AUDIT_LO, AUDIT_HI = 0.53, 0.58   # GLM audit interval for the 59.1% figure

CAND_NAMES = [
    "top1%", "top2%", "top5%", "p>=0.5", "p>=0.6", "p>=0.7", "p>=0.75",
    "top2%xB20>0.5", "top2%xB20>0.55", "p>=0.6xB20>0.5",
    "4model-top5%-intersect", "intersectxB20>0.5",
    "top1%xB20>0.5", "p>=0.6xret60>0",
]

def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return -1

def half_group(dt):
    return (dt.year, 0 if dt.month <= 6 else 1)

def load_year(year, prefix, ensemble):
    """One test year -> frame + boolean masks for the 14 candidates."""
    f = os.path.join(HERE, f"pred{prefix}_{year}.parquet")
    if not os.path.exists(f):
        raise FileNotFoundError(f"missing prediction file: {f}")
    t = pd.read_parquet(f)
    need = {"thscode", "date", "y", "yA", "p", "rank_pct"}
    if not need.issubset(t.columns):
        raise ValueError(f"{f}: missing columns {need - set(t.columns)}")
    t = t.reset_index(drop=True)
    t["date"] = pd.to_datetime(t["date"])
    mkt = pd.read_parquet(os.path.join(HERE, "data/mkt_features.parquet"),
                          columns=["date", "mkt_breadth20"])
    mkt["date"] = pd.to_datetime(mkt["date"])
    t = t.merge(mkt, on="date", how="left")
    if t["mkt_breadth20"].isna().any():
        raise ValueError(f"{f}: dates missing from mkt_features")
    import glob
    rf = sorted(glob.glob(os.path.join(HERE, f"data/by_year2/y={year}/*.parquet")))
    if not rf:
        raise FileNotFoundError(f"no by_year2 files for {year} (candidate 14 needs ret60)")
    r60 = pd.read_parquet(rf, columns=["thscode", "date", "ret60"])
    r60["date"] = pd.to_datetime(r60["date"])
    t = t.merge(r60, on=["thscode", "date"], how="left")
    cov = t["ret60"].notna().mean()
    if cov < 0.99:
        raise ValueError(f"{f}: ret60 merge coverage only {cov:.3f} (<0.99)")
    t["ret60"] = t["ret60"].fillna(0.0)
    if ensemble:
        inter = np.ones(len(t), dtype=bool)
        for pfx in ensemble:
            ef = os.path.join(HERE, f"pred{pfx}_{year}.parquet")
            if not os.path.exists(ef):
                raise FileNotFoundError(f"ensemble file missing: {ef}")
            e = pd.read_parquet(ef, columns=["thscode", "date", "rank_pct"])
            if "thscode" not in e.columns:
                raise ValueError(f"{ef}: no thscode, cannot align ensemble")
            e = e.rename(columns={"rank_pct": f"rk_{pfx}"})
            t = t.merge(e, on=["thscode", "date"], how="left")
            if t[f"rk_{pfx}"].isna().any():
                raise ValueError(f"{ef}: rank_pct merge incomplete for {year}")
            inter &= (t[f"rk_{pfx}"].to_numpy() > 0.95)
        t["inter"] = inter
    else:
        t["inter"] = False
    rp = t["rank_pct"].to_numpy()
    p = t["p"].to_numpy()
    b20 = t["mkt_breadth20"].to_numpy()
    r60 = t["ret60"].to_numpy() > 0
    inter = t["inter"].to_numpy()
    masks = [
        rp > 0.99, rp > 0.98, rp > 0.95,
        p >= 0.5, p >= 0.6, p >= 0.7, p >= 0.75,
        (rp > 0.98) & (b20 > 0.5), (rp > 0.98) & (b20 > 0.55),
        (p >= 0.6) & (b20 > 0.5),
        inter, inter & (b20 > 0.5),
        (rp > 0.99) & (b20 > 0.5), (p >= 0.6) & r60,
    ]
    return t, masks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-prefix", default="predE11")
    ap.add_argument("--years", default="2022,2023,2024,2025,2026")
    ap.add_argument("--h", type=int, default=H_DEFAULT)
    ap.add_argument("--b-perm", type=int, default=5000)
    ap.add_argument("--b-boot", type=int, default=2000)
    ap.add_argument("--ensemble", default=None,
                    help="comma-separated pred prefixes for candidates 11/12")
    ap.add_argument("--skip-ensemble", action="store_true",
                    help="run with K=12 (candidates 11/12 excluded); disclosed in report")
    ap.add_argument("--mem-floor-mb", type=int, default=2000)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    avail = mem_available_mb()
    if avail < args.mem_floor_mb:
        print(f"REFUSE: MemAvailable {avail}MB < floor {args.mem_floor_mb}MB; exit 2",
              flush=True)
        return 2
    years = [int(y) for y in args.years.split(",")]
    ensemble = [s for s in (args.ensemble or "").split(",") if s] or None
    if ensemble and len(ensemble) != 4:
        print("REFUSE: --ensemble needs exactly 4 prefixes", flush=True)
        return 2
    if ensemble and args.skip_ensemble:
        print("REFUSE: --ensemble and --skip-ensemble conflict", flush=True)
        return 2
    if not ensemble and not args.skip_ensemble:
        print("REFUSE: candidates 11/12 need --ensemble P1,P2,P3,P4 or "
              "--skip-ensemble (K=12 with disclosure); refusing silent K change",
              flush=True)
        return 2
    active = list(range(14)) if ensemble else [i for i in range(14) if i not in (10, 11)]
    K = len(active)
    prefix = args.pred_prefix
    report = args.report or os.path.join(HERE, f"cpcv_{prefix}_results.md")
    print(f"CPCV start: prefix={prefix} years={years} K={K} "
          f"ensemble={ensemble or 'SKIPPED'} b_perm={args.b_perm} "
          f"mem_avail={avail}MB", flush=True)

    mkt = pd.read_parquet(os.path.join(HERE, "data/mkt_features.parquet"),
                          columns=["date"])
    days = sorted(pd.to_datetime(mkt["date"]).dt.date)
    tpos = {d: i for i, d in enumerate(days)}

    day_rows, atom_rows = [], []
    obs = {}   # candidate idx -> [n, sum y (XS wins), sum yA (A wins)], pooled unpurged
    for y in years:
        t, masks = load_year(y, prefix, ensemble)
        t["tpos"] = t["date"].dt.date.map(tpos)
        if t["tpos"].isna().any():
            raise ValueError(f"pred dates missing from mkt calendar in {y}")
        yv = t["y"].to_numpy(np.float64)
        yav = t["yA"].to_numpy(np.float64)
        dates = t["date"].to_numpy()
        uniq, inv = np.unique(dates, return_inverse=True)
        M = np.stack([m.astype(np.int8) for m in masks], axis=1)[:, active]  # n x K
        codes, atom_id = np.unique(M, axis=0, return_inverse=True)
        atom_id = np.asarray(atom_id).reshape(-1)
        for c, ci in zip(active, range(K)):
            o = obs.setdefault(c, [0, 0.0, 0.0])
            o[0] += int(M[:, ci].sum())
            o[1] += float((M[:, ci] * yv).sum())
            o[2] += float((M[:, ci] * yav).sum())
        tpos_arr = t["tpos"].to_numpy()
        for di, d in enumerate(uniq):
            sel = inv == di
            Ms = M[sel]
            ts = pd.Timestamp(d)
            day_rows.append({
                "date": ts, "tpos": int(tpos_arr[sel][0]),
                "grp": half_group(ts), "N": int(sel.sum()),
                "Kxs": float(yv[sel].sum()), "Ka": float(yav[sel].sum()),
                "n_c": Ms.sum(axis=0).astype(np.int64),
                "wxs_c": (Ms * yv[sel][:, None]).sum(axis=0),
                "wa_c": (Ms * yav[sel][:, None]).sum(axis=0),
            })
            a_ids = atom_id[sel]
            sizes = np.bincount(a_ids, minlength=len(codes)).astype(np.int64)
            atom_rows.append({
                "date": ts, "codes": codes, "sizes": sizes,
                "Kxs": int(round(float(yv[sel].sum()))),
                "Ka": int(round(float(yav[sel].sum()))),
            })
        del t, masks, M
        print(f"loaded {y}: {len(uniq)} dates", flush=True)
    D = len(day_rows)
    print(f"dates total: {D}", flush=True)

    groups = sorted({r["grp"] for r in day_rows})
    assert len(groups) == 10, f"expected 10 half-year groups, got {len(groups)}: {groups}"
    grp_start, grp_end = {}, {}
    for r in day_rows:
        grp_start[r["grp"]] = min(grp_start.get(r["grp"], 10**9), r["tpos"])
        grp_end[r["grp"]] = max(grp_end.get(r["grp"], -1), r["tpos"])
    H = args.h

    # ---- observed pooled values (unpurged; reproduces the headline 59.1%) ----
    obs_rows = []
    for c in active:
        n, wx, wa = obs[c]
        obs_rows.append({"cand": CAND_NAMES[c], "n": n,
                         "winXS": wx / n if n else float("nan"),
                         "winA": wa / n if n else float("nan")})
    sel_obs = max(active, key=lambda c: obs[c][1] / obs[c][0])
    print("observed S (XS):", CAND_NAMES[sel_obs],
          f"winXS={obs[sel_obs][1]/obs[sel_obs][0]:.4f} "
          f"winA={obs[sel_obs][2]/obs[sel_obs][0]:.4f} n={obs[sel_obs][0]}", flush=True)

    # ---- Method A: CPCV, 45 paths ----
    paths = []
    for oos in itertools.combinations(range(10), 2):
        oos_g = {groups[i] for i in oos}
        oos_starts = [grp_start[g] for g in oos_g]
        is_rows, oos_rows = [], []
        for r in day_rows:
            if r["grp"] in oos_g:
                if r["tpos"] + H > grp_end[r["grp"]]:
                    continue  # label window crosses group boundary
                oos_rows.append(r)
            else:
                if any(s - 60 <= r["tpos"] < s for s in oos_starts):
                    continue  # 60-trading-day embargo before held-out start
                is_rows.append(r)
        def agg(rows):
            n = np.zeros(K); wx = np.zeros(K); wa = np.zeros(K)
            for r in rows:
                n += r["n_c"]; wx += r["wxs_c"]; wa += r["wa_c"]
            return n, wx, wa
        n_is, wx_is, _ = agg(is_rows)
        n_oos, wx_oos, wa_oos = agg(oos_rows)
        win_is = np.where(n_is > 0, wx_is / np.maximum(n_is, 1), np.nan)
        sel = int(np.nanargmax(win_is))
        win_oos = np.where(n_oos > 0, wx_oos / np.maximum(n_oos, 1), np.nan)
        paths.append({
            "oos_groups": [f"{g[0]}H{g[1]+1}" for g in sorted(oos_g)],
            "sel": CAND_NAMES[active[sel]], "sel_idx": sel,
            "oos_n": int(n_oos[sel]), "oos_winXS": float(win_oos[sel]),
            "oos_winA": float(wa_oos[sel] / max(n_oos[sel], 1)),
            "oos_winXS_all": [None if np.isnan(v) else round(float(v), 4)
                              for v in win_oos],
            "oos_n_all": [int(v) for v in n_oos],
            "is_n_sel": int(n_is[sel]),
            "_oos_day_totals": [(r["date"], int(r["n_c"][sel]),
                                 float(r["wxs_c"][sel])) for r in oos_rows],
        })
    pbo_hits = 0
    for p in paths:
        vals = [v for v in p["oos_winXS_all"] if v is not None]
        if p["oos_winXS"] < float(np.median(vals)):
            pbo_hits += 1
    pbo = pbo_hits / len(paths)
    wmean = (sum(p["oos_n"] * p["oos_winXS"] for p in paths)
             / sum(p["oos_n"] for p in paths))
    date_tot = {}
    for p in paths:
        for d, n, w in p["_oos_day_totals"]:
            a, b = date_tot.get(d, (0, 0.0))
            date_tot[d] = (a + n, b + w)
    dlist = sorted(date_tot)
    tn = np.array([date_tot[d][0] for d in dlist], dtype=np.float64)
    tw = np.array([date_tot[d][1] for d in dlist], dtype=np.float64)
    rng = np.random.default_rng(BOOT_SEED)
    boots = []
    for _ in range(args.b_boot):
        draw = rng.integers(0, len(dlist), size=len(dlist))
        boots.append(tw[draw].sum() / max(tn[draw].sum(), 1))
    boots = np.array(boots)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    print(f"CPCV: paths={len(paths)} wmean_winXS={wmean:.4f} "
          f"95%CI=[{ci_lo:.4f},{ci_hi:.4f}] PBO={pbo:.3f}", flush=True)
    for p in paths:
        del p["_oos_day_totals"]

    # ---- Method B: selection-aware permutation ----
    def perm_null_run(outcome):
        rngp = np.random.default_rng(PERM_SEED)
        B = args.b_perm
        tot_n = np.array([obs[c][0] for c in active], dtype=np.float64)
        acc = np.zeros((B, K), dtype=np.float64)
        for a in atom_rows:
            codes = a["codes"].astype(np.float64)   # n_atoms x K
            sizes = a["sizes"]
            Kw = a["Kxs"] if outcome == "XS" else a["Ka"]
            ntot = int(sizes.sum())
            if Kw <= 0:
                continue
            if Kw >= ntot:
                draws = np.tile(sizes[None, :], (B, 1))
            else:
                draws = rngp.multivariate_hypergeometric(sizes, Kw, size=B,
                                                         method="count")
            acc += draws @ codes
        rates = acc / tot_n[None, :]
        mx = rates.max(axis=1)
        sel_pos = active.index(sel_obs)
        return {"null_max_mean": float(mx.mean()), "null_max_sd": float(mx.std()),
                "null_max_q025": float(np.percentile(mx, 2.5)),
                "null_max_q975": float(np.percentile(mx, 97.5)),
                "null_max_q50": float(np.percentile(mx, 50)),
                "p_ge_obs": float((mx >= obs[sel_obs][1] / obs[sel_obs][0]).mean()),
                "cand_sel_null_mean": float(rates[:, sel_pos].mean()),
                "cand_sel_null_sd": float(rates[:, sel_pos].std()),
                "cand_sel_null_q025": float(np.percentile(rates[:, sel_pos], 2.5)),
                "cand_sel_null_q975": float(np.percentile(rates[:, sel_pos], 97.5))}
    null_xs = perm_null_run("XS")
    null_a = perm_null_run("A")
    print(f"perm XS: null_max mean={null_xs['null_max_mean']:.4f} "
          f"95%=[{null_xs['null_max_q025']:.4f},{null_xs['null_max_q975']:.4f}] "
          f"p={null_xs['p_ge_obs']:.4f}", flush=True)
    print(f"perm A: null_max mean={null_a['null_max_mean']:.4f} "
          f"95%=[{null_a['null_max_q025']:.4f},{null_a['null_max_q975']:.4f}] "
          f"p={null_a['p_ge_obs']:.4f}", flush=True)

    # ---- correction (winner's-curse style, candidate-specific null) ----
    obs_xs = obs[sel_obs][1] / obs[sel_obs][0]
    obs_a = obs[sel_obs][2] / obs[sel_obs][0]
    tot_n_all = sum(r["N"] for r in day_rows)
    tot_ka_all = sum(r["Ka"] for r in day_rows)
    base_a = tot_ka_all / tot_n_all
    bias_xs = null_xs["null_max_mean"] - 0.50
    bias_a = null_a["null_max_mean"] - base_a
    corr_xs = obs_xs - bias_xs
    corr_a = obs_a - bias_a
    corr_ci = (ci_lo - bias_xs, ci_hi - bias_xs)
    def verdict(lo, hi):
        if lo >= AUDIT_LO:
            return "成立 (compatible with audit interval [53%,58%])"
        return "降级 (CI lower bound < 53%)"
    v_cpcv = verdict(ci_lo, ci_hi)
    v_corr = verdict(corr_ci[0], corr_ci[1])

    result = {
        "protocol": "cpcv_design.md v2", "pred_prefix": prefix, "years": years,
        "H": H, "K": K, "K_note": ("full K=14" if ensemble else
            "K=12: candidates 11/12 excluded (--skip-ensemble); four-model "
            "composition unrecoverable (E8 ad-hoc, files void as leak); "
            "K=12 correction is a LOWER BOUND on the K=14 correction"),
        "ensemble": ensemble, "b_perm": args.b_perm, "b_boot": args.b_boot,
        "observed": obs_rows, "selected": CAND_NAMES[sel_obs],
        "observed_sel_winXS": obs_xs, "observed_sel_winA": obs_a,
        "observed_sel_n": int(obs[sel_obs][0]),
        "cpcv": {"paths": len(paths), "weighted_mean_winXS": wmean,
                 "dayblock_95ci": [ci_lo, ci_hi], "PBO": pbo,
                 "verdict": v_cpcv},
        "perm_xs": null_xs, "perm_a": null_a,
        "correction": {"bias_xs": bias_xs, "bias_a": bias_a,
                       "corrected_winXS": corr_xs, "corrected_winA": corr_a,
                       "corrected_95ci_xs": list(corr_ci),
                       "pooled_baseA": base_a, "verdict": v_corr},
        "audit_interval": [AUDIT_LO, AUDIT_HI],
        "paths": paths,
    }
    with open(report.replace(".md", ".json"), "w") as f:
        json.dump(result, f, indent=1, default=str)

    L = []
    L.append(f"# CPCV + 置换校正结果（协议 cpcv_design.md v2，{'正式' if prefix in ('predE11', 'E11') else 'PILOT（试点，非主结论）'}）")
    L.append("")
    L.append(f"- 底物：`{prefix}`，{years} 年，H={H}，候选 K={K}"
             + ("（完整 K=14）" if ensemble else
                "（K=12：候选 11/12 未执行——四模型组成无档可查，E8 为临时分析且文件已因泄漏作废；"
                "K=12 校正为 K=14 校正的下界，见末尾声明）"))
    L.append(f"- 置换 B={args.b_perm}（种子 {PERM_SEED}），day-block bootstrap B={args.b_boot}（种子 {BOOT_SEED}）")
    L.append("")
    L.append("## 观测值（未校正，与 59.1% 同口径，p≥0.6 桶）")
    L.append(f"- S 选出的候选：**{CAND_NAMES[sel_obs]}**，XS {obs_xs:.4f} / A {obs_a:.4f}，n={obs[sel_obs][0]:,}")
    L.append(f"- GLM 审计区间：[{AUDIT_LO:.0%}, {AUDIT_HI:.0%}]")
    L.append("")
    L.append("## 方法 A — CPCV（45 条路径，半年组 N=10，k=2）")
    L.append(f"- held-out 样本量加权均值 XS：**{wmean:.4f}**，day-block bootstrap 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]")
    L.append(f"- PBO：{pbo:.3f}（{pbo_hits}/{len(paths)} 条路径上 IS 最优候选的 OOS 胜率低于当期全部候选中位数）")
    L.append(f"- 判定：**{v_cpcv}**")
    L.append("")
    L.append("## 方法 B — 选择感知置换检验")
    L.append(f"- XS 口径：零分布 max 均值 {null_xs['null_max_mean']:.4f}，95% 区间 "
            f"[{null_xs['null_max_q025']:.4f}, {null_xs['null_max_q975']:.4f}]，"
            f"p（存在性佐证）={null_xs['p_ge_obs']:.4f}")
    L.append(f"- 绝对口径（扣成本）：零分布 max 均值 {null_a['null_max_mean']:.4f}，95% 区间 "
            f"[{null_a['null_max_q025']:.4f}, {null_a['null_max_q975']:.4f}]，"
            f"p={null_a['p_ge_obs']:.4f}；pooled 绝对基础率 {base_a:.4f}")
    L.append(f"- 被选候选自身零分布（XS）：均值 {null_xs['cand_sel_null_mean']:.4f}，"
            f"95% 区间 [{null_xs['cand_sel_null_q025']:.4f}, {null_xs['cand_sel_null_q975']:.4f}]")
    L.append("")
    L.append("## 校正后（最终引用对象）")
    L.append(f"- 选择偏差估计（XS）：{bias_xs:.4f}；校正后点估计 XS **{corr_xs:.4f}**，"
            f"95% CI [{corr_ci[0]:.4f}, {corr_ci[1]:.4f}]")
    L.append(f"- 校正后绝对胜率：**{corr_a:.4f}**（偏差估计 {bias_a:.4f}）")
    L.append(f"- 判定：**{v_corr}**")
    L.append("")
    L.append("## 候选集观测值（全量，未校正）")
    L.append("| 候选 | n | XS 胜率 | A 胜率 |")
    L.append("|---|---|---|---|")
    for r in obs_rows:
        L.append(f"| {r['cand']} | {r['n']:,} | {r['winXS']:.4f} | {r['winA']:.4f} |")
    L.append("")
    L.append("## 声明与局限")
    L.append("- 前置条件：预测须为 purged walk-forward 输出；若含训练期标签信息，置换会正确拒绝零假设，但无法区分真实边际与泄漏。")
    L.append("- 本协议只校正选择阶段的统计偏差（审计的 1–1.5pt）；结构部分 2–6pt（H/特征集/校准/集成/报告口径等上游自由度，数百次比较）不在校正范围内。")
    if not ensemble:
        L.append("- K=14→12 的缩减：候选 11/12（四模型交集）因 E8 组成无档可查且无 v3 姊妹模型而无法计算；"
                "K=12 下零分布 max 更低，故本校正为完整 K=14 校正的下界（即真实选择偏差 ≥ 本报告估计）。")
    L.append("- 2026 为不完整年度（截至数据末日），路径统计以样本量加权汇总为主口径。")
    L.append("- p 值仅作信号存在性佐证，不作量级判定。")
    with open(report, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"WROTE {report} + json", flush=True)
    print(f"VERDICT CPCV: {v_cpcv} | corrected: {v_corr}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
