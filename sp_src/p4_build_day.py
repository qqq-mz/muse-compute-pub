#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p4_build_day.py —— P4 前瞻纸面跟踪「步 B」：单日信号构建（工人端，sp/ 目录下运行）

【冻结内容，禁止在本文件内改动阈值 / 模型 / 参数】
  * 模型：p4_model_v1.2 = LightGBM + Isotonic 校准 + 大盘模型 mktdir（Release sp-p4-model）
    payload 键：version / model / iso / mktdir / features(58 = 50 个 *_r + 8 个市场特征)
                / rank_feats(50) / mkt_feats(8) / H=3 / iso_top=1.0
  * 信号单元（字面冻结，出处 P4_prereg.md §2）：
      PRIMARY = p>=0.6 且 p_up>=0.5 且 mkt_breadth20>0.5
      S3      = p>=0.6 且 p_up>=0.5 且 mkt_breadth20<=0.5
      S1      = p>=0.6 且 p_up<0.5
    p = Isotonic 校准后概率；p_up = mktdir 输出；阈值 0.6 / 0.5 出处 P4_prereg.md §2。
  * 硬下限：生产路径的信号日不得早于 2026-12-07（出处 P4_prereg.md §5）；
    仅显式 --allow-pre-floor 验收开关可跳过，否则 exit 2 且不落盘任何信号。
  * 评分口径（出处 P4_prereg.md §3）：主口径 open(t+1)->close(t+3)，扣 0.0015 成本，
    ret_exec = 调整后 close(t+3)/调整后 open(t+1) - 1 - 0.0015，win_exec = ret_exec>0；
    XS 胜率 = ret_exec 高于当日全部股票 ret_exec 的截面中位数；
    不可成交（入场日 open(t+1) 较前收涨 >= 0.098 或无开盘价）记 untradable，计入分母不剔除。
    —— 本文件只负责「出信号」，评分与不可成交判定由 p4_score.py 在 t+3 执行。
  * train/serve 口径差异（必须写明）：训练集 build_dataset5.py 的过滤为
        bars>=250 AND amt20>=3e7 AND tradable AND labelA/labelB 非空
    服务端在 t 收盘时无法知道 t+1 开盘价与未来标签，故本文件只施加「可算」的两道过滤
    （bars>=250、amt20>=3e7，与 build 同口径）；tradable / label 非空由 p4_score.py 在 t+3 判定。
    即：服务端口径 ⊇ 训练端口径（多出不可成交与无未来标签的样本）。
  * 特征：逐字复用 build_dataset5.py（调整数学、50 个特征公式、窗口），只保留信号日一行；
    截面 rank 复现 build 的 DuckDB 公式 (rank() OVER (PARTITION BY date ORDER BY c)-1)
    / nullif(count(*) OVER (PARTITION BY date)-1, 0)；对非 NaN 输入，pandas
    rank(method="min", na_option="bottom") 与 DuckDB RANK（ASC、同值同名次、NULLS LAST）一致。
    `na_option="bottom"` 与 DuckDB NULLS LAST 均给 NULL 数值名次（最大名次方向一致）；
    归一化值是否逐版本严格等价需另测；当前实现语义保持不变。

【退出码】0 成功；1 数据 / 自检 / 运行类失败；2 契约类失败（模型 sha 或版本不符、日期非法、内存门）。
"""

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from datetime import date as _date, datetime

import duckdb
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# ------------------------------------------------------------------ 冻结常量
P4_VERSION = "p4_model_v1.2"
FROZEN_SHA256 = "75e01af1ff27bb4c9d3800292a68a2e3eef16cad4ea45bc6baa74b3be3cd222c"
SIGNAL_P_MIN = 0.6        # P4_prereg.md §2（p 阈值）
PRIMARY_B20_MIN = 0.5     # P4_prereg.md §2（mkt_breadth20>0.5）
P_UP_MIN = 0.5            # P4_prereg.md §2（p_up 阈值）
UNTRADABLE_GAP = 0.098    # P4_prereg.md §3（不可成交判定；本文件不判定，仅口径说明）
EXEC_COST = 0.0015        # P4_prereg.md §3（执行成本；本文件不计算 ret，仅口径说明）
HARD_FLOOR_DATE = "2026-12-07"   # P4_prereg.md §5（信号日硬下限）
BARS_MIN = 250            # build_dataset5.py COPY 过滤口径（train/serve 一致）
AMT20_MIN = 3e7           # build_dataset5.py COPY 过滤口径（train/serve 一致）
SELFCHECK_N = 5           # 自检重叠日期数（P4_prereg.md §5）
SELFCHECK_TOL = 1e-6      # 自检逐项绝对差容忍度
EXIT_OK, EXIT_FAIL, EXIT_CONFIG = 0, 1, 2

# 50 个原始特征（build_dataset5.py FEATS，rank 特征为其加 _r）
FEATS = [
    "ret1", "ret3", "ret5", "ret10", "ret20", "ret60", "ma5_ratio", "ma20_ratio", "ma60_ratio",
    "vol10", "vol20", "vol60", "atr14", "volr5", "volr20", "rsi14", "macd_hist", "pos250", "dd60",
    "skew20", "limitup20", "gap1", "rs20", "rs60",
    "on10", "intra10", "shadow20", "vp_corr20", "share_chg", "downvol20", "voljump", "spike",
    "amihud20", "clv20", "streak",
    "de20", "vss20", "sva20", "acf20", "aer", "dpp20", "edc20", "cp20", "hvret20", "skewv20",
    "hhi20", "vqs20", "vac20", "rvrd20", "rverd20",
]
# 8 个市场特征（P4_prereg.md §2 / §3）
MKT_FEATS = ["mkt_ret1", "mkt_breadth", "mkt_disp", "mkt_ret20",
             "mkt_ret60", "mkt_breadth20", "mkt_vol20", "mkt_turn_chg"]


# ------------------------------------------------------------------ 小工具
def log(msg):
    print(msg, flush=True)


def fail(msg, code=EXIT_FAIL):
    print(f"P4_BUILD_DAY FAIL: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def warn(msg):
    print(f"P4_BUILD_DAY WARN: {msg}", file=sys.stderr, flush=True)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _is_hex64(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s)


def collect_sha_candidates(obj, path="", strict=True):
    """递归收集 manifest 中所有 64 位十六进制校验值（优先键名含 sha/hash/digest/checksum）。"""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if _is_hex64(v):
                kl = str(k).lower()
                if (not strict) or any(t in kl for t in ("sha", "hash", "digest", "checksum")):
                    out.append((p, v.lower()))
            out.extend(collect_sha_candidates(v, p, strict))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(collect_sha_candidates(v, f"{path}[{i}]", strict))
    return out


def mem_available_mb():
    """可用内存（MB）；无法读取时返回 None。"""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except (AttributeError, ValueError, OSError):
        return None


def parse_date(s):
    s = str(s).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def normalize_date_key(s):
    """任意日期列 -> naive datetime64[ns]（交易日零点，Asia/Shanghai 语义）。"""
    s = pd.Series(s)
    if pd.api.types.is_datetime64_any_dtype(s):
        out = pd.to_datetime(s)
    else:
        out = pd.Series([pd.Timestamp(v) if pd.notna(v) else pd.NaT for v in s], index=s.index)
    tz = getattr(out.dt, "tz", None)
    if tz is not None:
        out = out.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return out.dt.normalize()


def date_value_like(sample, sig_date):
    """按 mkt_features.parquet 中 date 列的既有类型构造同类型的新日日期值。"""
    if isinstance(sample, str):
        return sig_date.isoformat()
    if isinstance(sample, datetime):
        return pd.Timestamp(sig_date)
    if isinstance(sample, _date):
        return sig_date
    return pd.Timestamp(sig_date)


def roll(s, w, fn="mean"):
    return getattr(s.rolling(w), fn)()


# ------------------------------------------------------------------ 逐股特征（逐字复用 build_dataset5.py）
def build_stock_features(code, g, ev, mk_cum, mk_pos, mk_amt):
    """返回 (最后一行特征 dict, 全部日期数组, 未调整 ret1 数组（仅供 §7 市场特征聚合，与存量 mkt_features.parquet 口径一致；逐股特征仍用函数内调整后 ret）, turnover 数组, 行数 n)。

    与 build_dataset5.py 的差别仅：不计算标签（retA/labelA/labelB，新日无未来数据），
    只保留最后一行；其余调整数学、公式、窗口全部照搬。
    """
    g = g.reset_index(drop=True)
    n = len(g)
    c = g["c"].to_numpy(float)
    o = g["o"].to_numpy(float)
    dates = g["date"].to_numpy()
    ret = np.zeros(n)
    ret_raw = np.zeros(n)
    for i in range(1, n):
        ret_raw[i] = c[i] / c[i - 1] - 1.0
        e = ev.get((code, dates[i]))
        if e:
            div, bonus, ar, ap = e
            ex = (c[i - 1] - div + ap * ar) / (1.0 + bonus + ar)
            ret[i] = c[i] / ex - 1.0 if ex > 0 else c[i] / c[i - 1] - 1.0
        else:
            ret[i] = c[i] / c[i - 1] - 1.0
    f = np.cumprod(1.0 + ret) / (c / c[0])
    ac = pd.Series(c * f)
    ao = pd.Series(o * f)
    ah = pd.Series(g["h"].to_numpy(float) * f)
    al = pd.Series(g["l"].to_numpy(float) * f)
    v = pd.Series(g["v"].to_numpy(float))
    amt = pd.Series(g["amt"].to_numpy(float))
    d = pd.DataFrame({"thscode": code, "date": dates})
    d["ret1"] = ret
    for w in (3, 5, 10, 20, 60):
        d[f"ret{w}"] = ac.pct_change(w)
    for w in (5, 20, 60):
        d[f"ma{w}_ratio"] = ac / roll(ac, w) - 1
    r1 = pd.Series(ret)
    for w in (10, 20, 60):
        d[f"vol{w}"] = roll(r1, w, "std")
    d["atr14"] = roll(ah - al, 14) / ac
    d["volr5"] = v / roll(v, 5)
    d["volr20"] = v / roll(v, 20)
    d["amt20"] = roll(amt, 20)
    delta = ac.diff()
    up = roll(delta.clip(lower=0), 14)
    dn = roll(-delta.clip(upper=0), 14)
    d["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    ema12 = ac.ewm(span=12, adjust=False).mean()
    ema26 = ac.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    d["macd_hist"] = (dif - dea) / ac
    hi250 = roll(ac, 250, "max")
    lo250 = roll(ac, 250, "min")
    d["pos250"] = (ac - lo250) / (hi250 - lo250).replace(0, np.nan)
    d["dd60"] = ac / roll(ac, 60, "max") - 1
    d["skew20"] = r1.rolling(20).skew()
    d["limitup20"] = roll((r1 > 0.095).astype(float), 20, "sum")
    d["gap1"] = ao / ac.shift(1) - 1
    mi = np.array([mk_pos.get(x, -1) for x in dates])
    for w, col in ((20, "rs20"), (60, "rs60")):
        mret = np.where(mi >= w, mk_cum[mi] / mk_cum[np.maximum(mi - w, 0)] - 1, np.nan)
        d[col] = d[f"ret{w}"].to_numpy() - mret
    # ---- batch 1 features ----
    on = np.log(ao / ac.shift(1))
    intra = np.log(ac / ao)
    d["on10"] = roll(on, 10, "sum")
    d["intra10"] = roll(intra, 10, "sum")
    rng_hl = (ah - al).replace(0, np.nan)
    d["shadow20"] = roll(((ah - pd.concat([ao, ac], axis=1).max(axis=1)) -
                           (pd.concat([ao, ac], axis=1).min(axis=1) - al)) / rng_hl, 20)
    d["vp_corr20"] = r1.rolling(20).corr(np.log(amt.replace(0, np.nan)))
    mkt_amt = pd.Series([mk_amt.get(x, np.nan) for x in dates])
    share = amt / mkt_amt
    d["share_chg"] = share - roll(share, 10)
    dn_amt = amt.where(r1 < 0, 0.0)
    up_amt = amt.where(r1 > 0, 0.0)
    d["downvol20"] = roll(dn_amt, 20, "sum") / roll(up_amt, 20, "sum").replace(0, np.nan)
    d["voljump"] = roll(r1, 5, "std") / roll(r1, 60, "std").replace(0, np.nan) - 1
    d["spike"] = amt / roll(amt, 20, "max")
    d["amihud20"] = roll(r1.abs() / amt.replace(0, np.nan), 20)
    d["clv20"] = roll((2 * ac - ah - al) / rng_hl, 20)
    sgn = np.sign(ret)
    run_id = pd.Series((sgn != np.roll(sgn, 1)).cumsum())
    run_len = pd.Series(sgn).groupby(run_id).cumcount() + 1
    d["streak"] = (run_len * np.where(sgn > 0, 1.0, np.where(sgn < 0, -1.0, 0.0))) / 10.0
    # ---- batch 2 features ----
    lr = np.log(ac / ac.shift(1))
    rng_i = ((ah - al) / ac).to_numpy(float)
    lrn = lr.to_numpy(float)
    vn = v.to_numpy(float)
    alr = np.abs(lrn)
    s5 = lr.rolling(5).std(ddof=0)
    s20 = lr.rolling(20).std(ddof=0)
    d["de20"] = roll(lr, 20, "sum") / roll(lr.abs(), 20, "sum").replace(0, np.nan)
    d["vss20"] = ((s5 - s20).abs() / (s5 + s20).replace(0, np.nan))
    dsv = roll(lr.clip(upper=0) ** 2, 20)
    usv = roll(lr.clip(lower=0) ** 2, 20)
    d["sva20"] = (dsv - usv) / (dsv + usv).replace(0, np.nan)
    d["dpp20"] = roll((-lr).clip(lower=0), 20, "sum") / roll(lr.abs(), 20, "sum").replace(0, np.nan)
    d["aer"] = pd.Series(rng_i).rolling(5).mean() / pd.Series(rng_i).shift(5).rolling(20).mean().replace(0, np.nan)
    dd20 = 1 - ac / roll(ac, 20, "max")
    d["cp20"] = dd20 / (s20 * np.sqrt(20)).replace(0, np.nan)
    d["skewv20"] = np.log1p(v).rolling(20).skew()
    d["hhi20"] = roll(v ** 2, 20, "sum") / (roll(v, 20, "sum") ** 2).replace(0, np.nan)
    d["vac20"] = np.log1p(v).rolling(20).corr(pd.Series(rng_i))
    for col in ("acf20", "edc20", "hvret20", "vqs20", "rvrd20", "rverd20"):
        d[col] = np.nan
    if n >= 21:
        W = 20
        alr_w = sliding_window_view(alr, W)
        d_acf = np.full(n, np.nan)
        d_edc = np.full(n, np.nan)
        d_hvr = np.full(n, np.nan)
        x = np.arange(W, dtype=float)
        xc = x - x.mean()
        vx = float((xc ** 2).sum())
        lr_w = sliding_window_view(lrn, W)
        v_w = sliding_window_view(vn, W)
        prev_alr = np.concatenate([[np.nan], alr[:-1]])
        palr_w = sliding_window_view(prev_alr, W)
        a = alr_w - np.nanmean(alr_w, axis=1, keepdims=True)
        b = palr_w - np.nanmean(palr_w, axis=1, keepdims=True)
        den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
        d_acf[W - 1:] = np.where(den > 0, (a * b).sum(1) / np.where(den == 0, 1, den), np.nan)
        d_edc[W - 1:] = np.nanmax(alr_w, axis=1) / np.nansum(alr_w, axis=1)
        am = np.argmax(v_w, axis=1)
        d_hvr[W - 1:] = lr_w[np.arange(len(am)), am]
        vs = np.sort(v_w, axis=1)
        p = (np.arange(1, W + 1) - 0.5) / W
        pc = p - p.mean()
        vp = float((pc ** 2).sum())
        beta_q = ((vs - vs.mean(axis=1, keepdims=True)) * pc).sum(1) / vp
        d_vqs = np.full(n, np.nan)
        d_vqs[W - 1:] = beta_q / np.where(vs.mean(1) == 0, np.nan, vs.mean(1))
        d["vqs20"] = d_vqs

        def rank_slope(mat):
            order = np.argsort(mat, axis=1)
            ranks = np.empty_like(order, dtype=float)
            np.put_along_axis(ranks, order,
                              np.broadcast_to(np.arange(1, W + 1, dtype=float), mat.shape), axis=1)
            q = ranks / W
            return ((q - q.mean(axis=1, keepdims=True)) * xc).sum(1) / vx

        d_rvr = np.full(n, np.nan)
        d_rvr[W - 1:] = rank_slope(v_w)
        d["rvrd20"] = d_rvr
        e = (s5 / s20.replace(0, np.nan)).to_numpy(float)
        e_w = sliding_window_view(e, W)
        ok = np.isfinite(e_w).all(axis=1)
        d_rve = np.full(n, np.nan)
        if ok.any():
            tmp = np.where(ok, rank_slope(np.where(np.isfinite(e_w), e_w, 0.0)), np.nan)
            d_rve[W - 1:] = tmp
        d["rverd20"] = d_rve
        d["acf20"] = d_acf
        d["edc20"] = d_edc
        d["hvret20"] = d_hvr
    # ---- 不算标签（新日无未来数据），只保留 bars 计数 ----
    d["bars"] = np.arange(n)
    for col in d.columns:
        if col not in ("thscode", "date"):
            d[col] = d[col].astype("float32")
    last = d.iloc[-1]
    row = {c: float(last[c]) for c in FEATS}
    row["amt20"] = float(last["amt20"])
    row["bars"] = int(last["bars"])
    row["date"] = last["date"]
    return row, dates, ret_raw, g["amt"].to_numpy(float), n


# ------------------------------------------------------------------ 主流程
def main(argv=None):
    t0 = time.time()
    ap = argparse.ArgumentParser(description="P4 单日信号构建（冻结模型 p4_model_v1.2）")
    ap.add_argument("--date", default=None, help="信号日 YYYY-MM-DD（默认取 daily_k_full.parquet 最大日期）")
    ap.add_argument("--mem-floor-mb", type=int, default=1500, help="可用内存下限（MB），默认 1500")
    ap.add_argument("--allow-low-mem", action="store_true", help="低于内存门时仍然放行")
    ap.add_argument(
        "--allow-pre-floor",
        action="store_true",
        help="仅供验收对照：允许信号日早于硬下限（默认关闭，生产路径不得使用）",
    )
    args = ap.parse_args(argv)

    # ---- 路径 ----
    here = os.path.dirname(os.path.abspath(__file__))
    base = here
    for cand in (here, os.getcwd()):
        if os.path.isdir(os.path.join(cand, "data")):
            base = cand
            break
    K_PATH = os.path.join(base, "data", "daily_k_full.parquet")
    ADJ_PATH = os.path.join(base, "data", "adjustment_factors.parquet")
    MKT_PATH = os.path.join(base, "data", "mkt_features.parquet")
    MODEL_PATH = os.path.join(base, "p4_model_v1.2.pkl")
    MANIFEST_PATH = os.path.join(base, "p4_model_manifest_v1.2.json")
    for p in (K_PATH, ADJ_PATH, MKT_PATH, MODEL_PATH, MANIFEST_PATH):
        if not os.path.exists(p):
            fail(f"缺少输入文件: {p}", EXIT_FAIL)

    # ---- 1a. 内存门 ----
    avail = mem_available_mb()
    if avail is None:
        warn("无法读取可用内存，跳过内存门（继续执行）")
    else:
        log(f"mem available: {avail:.0f}MB (floor {args.mem_floor_mb}MB)")
        if avail < args.mem_floor_mb:
            if not args.allow_low_mem:
                fail(f"可用内存 {avail:.0f}MB < 内存门 {args.mem_floor_mb}MB（需 --allow-low-mem 放行）", EXIT_CONFIG)
            warn(f"可用内存 {avail:.0f}MB < {args.mem_floor_mb}MB，但已指定 --allow-low-mem")

    # ---- 1b. 模型 sha256 与冻结值、manifest 同时一致 ----
    sha = sha256_file(MODEL_PATH)
    if sha != FROZEN_SHA256:
        fail(f"模型 sha256 不符：实际 {sha}，冻结要求 {FROZEN_SHA256}", EXIT_CONFIG)
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as e:
        fail(f"manifest 读取失败: {e}", EXIT_CONFIG)
    cands = collect_sha_candidates(manifest, strict=True) or collect_sha_candidates(manifest, strict=False)
    if not cands:
        fail("manifest 中未找到任何 sha256 校验值，无法校验模型完整性", EXIT_CONFIG)
    if FROZEN_SHA256 not in [h for _, h in cands]:
        fail(f"manifest 未记录冻结模型 sha256 {FROZEN_SHA256}：manifest 记录 {[(p, h) for p, h in cands]}", EXIT_CONFIG)
    log(f"model sha256 OK: {sha}")
    if not isinstance(manifest, dict):
        fail("manifest 顶层必须是 JSON 对象", EXIT_CONFIG)
    if "version" not in manifest:
        fail("manifest 缺少键 version", EXIT_CONFIG)
    mver = manifest["version"]
    if str(mver) != P4_VERSION:
        fail(f"manifest version={mver} 与冻结版本 {P4_VERSION} 不符", EXIT_CONFIG)
    if "iso_top" not in manifest:
        fail("manifest 缺少键 iso_top", EXIT_CONFIG)
    try:
        iso_top = float(manifest["iso_top"])
    except (TypeError, ValueError):
        fail(f"manifest iso_top 非法: {manifest['iso_top']!r}", EXIT_CONFIG)
    if not np.isfinite(iso_top) or iso_top != 1.0:
        fail(f"manifest iso_top={iso_top} != 冻结值 1.0", EXIT_CONFIG)

    # ---- 1c. 载入冻结模型并校验 payload ----
    try:
        with open(MODEL_PATH, "rb") as f:
            art = pickle.load(f)
    except Exception as e:
        fail(f"模型载入失败: {e}", EXIT_CONFIG)
    for k in ("version", "model", "iso", "mktdir", "features", "rank_feats", "mkt_feats", "H", "iso_top"):
        if k not in art:
            fail(f"模型 payload 缺少键 {k}", EXIT_CONFIG)
    if art["version"] != P4_VERSION:
        fail(f"模型 version={art['version']} != {P4_VERSION}", EXIT_CONFIG)
    if art["H"] != 3:
        fail(f"模型 H={art['H']} != 3", EXIT_CONFIG)
    try:
        payload_iso_top = float(art["iso_top"])
    except (TypeError, ValueError):
        fail(f"模型 payload iso_top 非法: {art['iso_top']!r}", EXIT_CONFIG)
    if not np.isfinite(payload_iso_top) or payload_iso_top != 1.0:
        fail(f"模型 payload iso_top={payload_iso_top} != 冻结值 1.0", EXIT_CONFIG)
    if len(art["features"]) != 58:
        fail(f"模型 features 数量 {len(art['features'])} != 58", EXIT_CONFIG)
    if list(art["features"]) != [f"{c}_r" for c in FEATS] + MKT_FEATS:
        fail(f"模型 features 顺序与冻结 58 特征清单不一致: {list(art['features'])}", EXIT_CONFIG)
    if len(art["rank_feats"]) != 50 or len(art["mkt_feats"]) != 8:
        fail(f"模型 rank_feats/mkt_feats 数量异常: {len(art['rank_feats'])}/{len(art['mkt_feats'])}", EXIT_CONFIG)
    if sorted(map(str, art["rank_feats"])) != sorted(f"{c}_r" for c in FEATS):
        fail(f"模型 rank_feats 与冻结 50 特征清单不一致: {sorted(art['rank_feats'])}", EXIT_CONFIG)
    if list(art["mkt_feats"]) != MKT_FEATS:
        fail(f"模型 mkt_feats 顺序与冻结 8 市场特征清单不一致: {list(art['mkt_feats'])}", EXIT_CONFIG)
    model, iso, mktdir = art["model"], art["iso"], art["mktdir"]
    feat_order = list(map(str, art["features"]))
    mkt_order = list(map(str, art["mkt_feats"]))
    log(f"model OK: version={art['version']} features={len(feat_order)} H={art['H']}")

    # ---- 2. 信号日合法性 ----
    con = duckdb.connect()
    try:
        k_columns = {r[0] for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{K_PATH}')"
        ).fetchall()}
    except Exception as e:
        fail(f"daily_k_full.parquet schema 读取失败: {e}", EXIT_FAIL)
    if "date_ms" not in k_columns:
        fail("daily_k_full.parquet 只接受 date_ms 列（缺少 date_ms 列）", EXIT_FAIL)
    mem_limit_gb = 5.0 if avail is None else min(5.0, max(0.5, avail * 0.6 / 1024.0))
    con.execute(f"PRAGMA memory_limit='{mem_limit_gb:.1f}GB'")
    con.execute("PRAGMA threads=4")
    max_ms = con.execute(f"SELECT max(date_ms) FROM read_parquet('{K_PATH}')").fetchone()[0]
    if max_ms is None:
        fail("daily_k_full.parquet 无任何数据", EXIT_FAIL)
    max_date = pd.to_datetime(max_ms, unit="ms", utc=True).tz_convert("Asia/Shanghai").date()
    if args.date is None:
        sig_date = max_date
    else:
        sig_date = parse_date(args.date)
        if sig_date is None:
            fail(f"--date 格式非法: {args.date}（需 YYYY-MM-DD）", EXIT_CONFIG)
    floor = datetime.strptime(HARD_FLOOR_DATE, "%Y-%m-%d").date()
    if sig_date < floor:
        if not args.allow_pre_floor:
            fail(f"信号日 {sig_date} 早于硬下限 {HARD_FLOOR_DATE}（P4_prereg.md §5），拒绝执行、不落盘 [HARD_FLOOR_REFUSED]", EXIT_CONFIG)
        warn(f"信号日 {sig_date} 早于硬下限 {HARD_FLOOR_DATE}，已通过显式 --allow-pre-floor 放行")
    if sig_date > max_date:
        fail(f"信号日 {sig_date} 晚于 daily_k 最大日期 {max_date}", EXIT_CONFIG)
    log(f"signal date: {sig_date} (max date in data: {max_date})")

    # ---- 3. 市场预处理（照搬 build_dataset5.py 开头的 market pre-pass） ----
    mk = con.execute(f"""
      WITH px AS (SELECT thscode, date_ms, close_price c,
                  lag(close_price) OVER (PARTITION BY thscode ORDER BY date_ms) pc,
                  turnover amt
                  FROM read_parquet('{K_PATH}'))
      SELECT date_ms, avg(c/pc - 1), sum(amt) FROM px WHERE pc IS NOT NULL GROUP BY date_ms ORDER BY date_ms
    """).fetchall()
    mk_dates = pd.to_datetime([r[0] for r in mk], unit="ms", utc=True).tz_convert("Asia/Shanghai").date
    mk_ret = np.array([r[1] for r in mk], float)
    mk_cum = np.cumprod(1 + mk_ret)
    mk_amt = {d: r[2] for d, r in zip(mk_dates, mk)}
    mk_pos = {d: i for i, d in enumerate(mk_dates)}
    if sig_date not in mk_pos:
        fail(f"信号日 {sig_date} 不在 daily_k 的交易日序列中（非交易日或无数据）", EXIT_CONFIG)
    log(f"market pre-pass ready: {len(mk_dates)} trading days")

    # ---- 4. 载入截至信号日的全部历史 bars（保留每股首行 anchor）与除权因子 ----
    hi_ms = int(pd.Timestamp(sig_date.isoformat(), tz="Asia/Shanghai").tz_convert("UTC").value // 10 ** 6) + 86_400_000 - 1
    k = con.execute(f"""
      SELECT thscode, date_ms, open_price o, high_price h, low_price l, close_price c,
             volume v, turnover amt
      FROM read_parquet('{K_PATH}')
      WHERE date_ms <= {hi_ms}
      ORDER BY thscode, date_ms
    """).df()
    if len(k) == 0:
        fail(f"信号日 {sig_date} 无行情数据", EXIT_FAIL)
    k["date"] = pd.to_datetime(k["date_ms"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.date
    adj = con.execute(f"""
      SELECT thscode, ex_date_ms, dividend_per_share div, per_share_bonus bonus,
             allotment_ratio ar, allotment_price ap
      FROM read_parquet('{ADJ_PATH}')
    """).df()
    adj["date"] = pd.to_datetime(adj["ex_date_ms"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.date
    # 与 build_dataset5.py:39 逐字一致。
    ev = {
        (r.thscode, r.date): (
            r.div or 0.0,
            r.bonus or 0.0,
            r.ar or 0.0,
            r.ap or 0.0,
        )
        for r in adj.itertuples()
    }
    del adj
    log(f"bars loaded: {len(k)} rows, {k['thscode'].nunique()} stocks, adjustments: {len(ev)}")

    # ---- 5. 逐股特征 + 当日市场日频序列（全部股票未调整 ret1；市场特征口径须与存量 mkt_features.parquet 一致，训练时市场特征由未调整收盘价算得） ----
    rows = []
    dates_all, ret_all, amt_all, first_all = [], [], [], []
    nstocks = 0
    for code, g in k.groupby("thscode", sort=False):
        nstocks += 1
        row, dates, ret_mkt, amt_arr, n = build_stock_features(code, g, ev, mk_cum, mk_pos, mk_amt)
        # 市场日频聚合用全部股票（不设 bars/amt20 门槛）
        first = np.zeros(n, dtype=bool)
        first[0] = True
        dates_all.append(dates)
        ret_all.append(ret_mkt)
        amt_all.append(amt_arr)
        first_all.append(first)
        # 信号行：bars>=250（build 口径：bars=np.arange(n)，故 n>=251）且 amt20>=3e7
        if n - 1 < BARS_MIN:
            continue
        if row["date"] != sig_date:
            continue          # 当日停牌/无 bar
        if not (row["amt20"] >= AMT20_MIN):
            continue
        row.pop("date")
        row["thscode"] = code
        rows.append(row)
        if nstocks % 1000 == 0:
            log(f"  processed {nstocks} stocks, universe {len(rows)}")
    if len(rows) == 0:
        fail(f"信号日 {sig_date} 无股票通过 bars>={BARS_MIN} 且 amt20>={AMT20_MIN:.0f} 过滤", EXIT_FAIL)
    log(f"universe rows (bars/amt20 passed): {len(rows)}")

    univ = pd.DataFrame(rows)
    univ = univ[["thscode"] + FEATS + ["amt20"]]

    # ---- 6. 截面 rank（复现 build 的 DuckDB 公式） ----
    # build: (rank() OVER (PARTITION BY date ORDER BY c) - 1) / nullif(count(*) OVER (PARTITION BY date) - 1, 0)
    # 对非 NaN 输入，pandas rank(method="min") 对应 SQL RANK（ASC、同值同名次），na_option="bottom" 对应 NULLS LAST。
    # `na_option="bottom"` 与 DuckDB NULLS LAST 均给 NULL 数值名次（最大名次方向一致）；
    # 归一化值是否逐版本严格等价需另测；当前实现语义保持不变。
    # build 的 rank 算在 float32 存储值上，故先 cast float32。
    for c in FEATS:
        univ[c] = univ[c].astype("float32")
    N = len(univ)
    den = N - 1
    for c in FEATS:
        r = univ[c].rank(method="min", na_option="bottom")
        univ[c + "_r"] = (r - 1) / den if den > 0 else np.nan
    log(f"cross-sectional rank computed over N={N} rows")

    # ---- mkt_features 输入预检（须在任何产物落盘前完成） ----
    hist = pd.read_parquet(MKT_PATH)
    if "date" not in hist.columns:
        fail("mkt_features.parquet 缺少 date 列", EXIT_FAIL)
    missing = [f for f in MKT_FEATS if f not in hist.columns]
    if missing:
        fail(f"mkt_features.parquet 缺少市场特征列: {missing}", EXIT_FAIL)
    hist = hist.copy()
    # pandas 通常将 DATE 读为 object + datetime.date；dtype 与精确值类型共同断言。
    # date 分支仅允许 object 中的精确 datetime.date；字符串分支允许 object 或明确 StringDtype。
    hist_date = hist["date"]
    hist_date_dtype = hist_date.dtype
    hist_date_values = hist_date.dropna()
    datetime64_dtype = pd.api.types.is_datetime64_any_dtype(hist_date_dtype)
    object_dtype = pd.api.types.is_object_dtype(hist_date_dtype)
    string_dtype = isinstance(hist_date_dtype, pd.StringDtype)
    date_value_dtype = (
        object_dtype
        and len(hist_date_values) > 0
        and all(type(v) is _date for v in hist_date_values)
    )
    str_value_dtype = (
        (object_dtype or string_dtype)
        and len(hist_date_values) > 0
        and all(type(v) is str for v in hist_date_values)
    )
    if not (datetime64_dtype or date_value_dtype or str_value_dtype):
        fail(
            f"mkt_features.parquet date 列 dtype 非法: {hist_date_dtype}（仅允许 datetime64/date/str）",
            EXIT_CONFIG,
        )
    sample = next((v for v in hist_date if pd.notna(v)), None)

    # ---- 7. 当日市场特征（重算序列：全部股票未调整 ret1（与存量 mkt_features.parquet 口径一致）的统计量 + 滚动窗口） ----
    mkt_raw = pd.DataFrame({
        "date": np.concatenate(dates_all),
        "ret1": np.concatenate(ret_all),
        "amt": np.concatenate(amt_all),
        "first": np.concatenate(first_all),
    })
    mkt_raw["pos"] = np.where(mkt_raw["ret1"] > 0, 1.0, 0.0)
    valid = mkt_raw[~mkt_raw["first"]]          # 剔除每股首行（无前收，与 pre-pass 的 pc IS NOT NULL 一致）
    gv = valid.groupby("date")
    mkt_daily = pd.DataFrame({
        "mkt_ret1": gv["ret1"].mean(),
        "mkt_breadth": gv["pos"].mean(),
        "mkt_disp": gv["ret1"].std(ddof=1),
    })
    # 与 build_dataset5.py pre-pass（WHERE pc IS NOT NULL 的 sum(amt)）及存量 mkt_features.parquet 一致。
    mkt_daily["mkt_turnover"] = gv["amt"].sum()
    mkt_daily.index = normalize_date_key(mkt_daily.index)
    mkt_daily = mkt_daily.sort_index()
    mkt_daily["mkt_ret20"] = mkt_daily["mkt_ret1"].rolling(20).mean()
    mkt_daily["mkt_ret60"] = mkt_daily["mkt_ret1"].rolling(60).mean()
    mkt_daily["mkt_breadth20"] = mkt_daily["mkt_breadth"].rolling(20).mean()
    mkt_daily["mkt_vol20"] = mkt_daily["mkt_ret1"].rolling(20).std(ddof=1)
    mkt_daily["mkt_turn_chg"] = (mkt_daily["mkt_turnover"] /
                                 mkt_daily["mkt_turnover"].rolling(20).mean() - 1.0)
    sig_ts = pd.Timestamp(sig_date)
    if sig_ts not in mkt_daily.index:
        fail(f"重算市场序列中缺少信号日 {sig_date}", EXIT_FAIL)
    mkt_vals = {f: float(mkt_daily.loc[sig_ts, f]) for f in MKT_FEATS}
    bad = {f: v for f, v in mkt_vals.items() if not np.isfinite(v)}
    if bad:
        fail(f"信号日 {sig_date} 市场特征存在空值: {bad}", EXIT_FAIL)
    log("mkt features: " + json.dumps(mkt_vals, ensure_ascii=False))

    # ---- 8. 自检硬门：最近 5 个重叠日期的 8 个市场特征逐项比对 ----
    hist["_key"] = normalize_date_key(hist["date"]).to_numpy()
    dup_mask = hist["_key"].duplicated(keep=False)
    if bool(dup_mask.any()):
        dup_dates = hist.loc[dup_mask, "date"].astype(str).unique().tolist()[:20]
        fail(f"mkt_features.parquet 日期重复: {dup_dates}", EXIT_FAIL)
    hist_idx = hist.set_index("_key", drop=False)
    overlap = sorted(set(hist_idx.index) & set(mkt_daily.index))
    if len(overlap) < SELFCHECK_N:
        fail(f"自检重叠日期不足 {SELFCHECK_N} 个（实际 {len(overlap)}），无法验证市场特征一致性", EXIT_FAIL)
    check_dates = overlap[-SELFCHECK_N:]
    mismatches = []
    max_diff = 0.0
    for dt in check_dates:
        for f in MKT_FEATS:
            ours = float(mkt_daily.loc[dt, f])
            theirs = float(hist_idx.loc[dt, f])
            if np.isnan(ours) and np.isnan(theirs):
                continue
            if np.isnan(ours) or np.isnan(theirs):
                mismatches.append((str(dt.date()), f, ours, theirs, float("inf")))
                max_diff = float("inf")
                continue
            diff = abs(ours - theirs)
            max_diff = max(max_diff, diff)
            if diff >= SELFCHECK_TOL:
                mismatches.append((str(dt.date()), f, ours, theirs, diff))
    if mismatches:
        for m in mismatches:
            print(f"P4_BUILD_DAY SELFCHECK MISMATCH date={m[0]} feat={m[1]} recomputed={m[2]!r} "
                  f"stored={m[3]!r} abs_diff={m[4]!r}", file=sys.stderr, flush=True)
        fail(f"市场特征自检未通过（max abs diff {max_diff:.3e} >= {SELFCHECK_TOL:.0e}），不写信号", EXIT_FAIL)
    log(f"mkt self-check OK on {len(check_dates)} dates, max abs diff={max_diff:.3e}")

    # ---- 9. 打分（冻结模型：predict_proba -> iso.predict；mktdir 给 p_up） ----
    X = pd.DataFrame(index=univ.index)
    for c in FEATS:
        X[c + "_r"] = univ[c + "_r"].to_numpy(float)
    for f in MKT_FEATS:
        X[f] = float(mkt_vals[f])
    X = X[feat_order]

    def positive_index(est):
        classes = list(getattr(est, "classes_", [0, 1]))
        return classes.index(1) if 1 in classes else len(classes) - 1

    raw_p = np.asarray(model.predict_proba(X))[:, positive_index(model)]
    p = np.asarray(iso.predict(raw_p), dtype=float)
    mkt_row = np.array([[float(mkt_vals[f]) for f in mkt_order]], dtype=float)
    p_up = float(np.asarray(mktdir.predict_proba(mkt_row))[:, positive_index(mktdir)][0])
    if not np.isfinite(p).all() or not np.isfinite(p_up):
        fail("打分输出含非有限值（p/p_up），拒绝落盘", EXIT_FAIL)
    b20 = float(mkt_vals["mkt_breadth20"])
    log(f"scored {len(p)} rows; p_up={p_up:.6f} b20={b20:.6f}")

    # ---- 10. 落盘 ----
    ymd = sig_date.strftime("%Y%m%d")
    pred_path = os.path.join(base, f"pred_day_{ymd}.parquet")
    sig_path = os.path.join(base, f"signals_day_{ymd}.json")
    mkt_out_path = os.path.join(base, "mkt_features_updated.parquet")

    pred = pd.DataFrame({
        "thscode": univ["thscode"].to_numpy(),
        "date": pd.to_datetime([sig_date] * len(univ)),
        "p": p,
        "b20": b20,
        "p_up": p_up,
    })
    pred.to_parquet(pred_path, index=False)

    p_ge_mask = p >= SIGNAL_P_MIN
    primary_mask = (
        (p >= SIGNAL_P_MIN)
        & (p_up >= P_UP_MIN)
        & (b20 > PRIMARY_B20_MIN)
    )
    s3_mask = (
        (p >= SIGNAL_P_MIN)
        & (p_up >= P_UP_MIN)
        & (b20 <= PRIMARY_B20_MIN)
    )
    s1_mask = (
        (p >= SIGNAL_P_MIN)
        & (p_up < P_UP_MIN)
    )
    sig_list = []
    order = np.argsort(-p, kind="stable")
    for i in order:
        if not p_ge_mask[i]:
            continue
        sig_list.append({
            "thscode": str(univ["thscode"].iloc[i]),
            "p": float(p[i]),
            "PRIMARY": bool(primary_mask[i]),
            "S3": bool(s3_mask[i]),
            "S1": bool(s1_mask[i]),
        })
    universe_note = (
        f"train(build_dataset5.py): bars>={BARS_MIN} AND amt20>={AMT20_MIN:.0f} AND tradable "
        f"AND labelA/labelB 非空；serve(本文件): bars>={BARS_MIN} AND amt20>={AMT20_MIN:.0f}"
        f"（t 收盘时 t+1 开盘价与未来标签未知，故不做 tradable/label 过滤，服务端口径 ⊇ 训练端口径）；"
        f"不可成交（入场 open(t+1) 较前收涨>={UNTRADABLE_GAP} 或无开盘价）与 ret_exec"
        f"（扣 {EXEC_COST} 成本，win_exec=ret_exec>0，XS=截面中位数以上）由 p4_score.py 在 t+3 判定，计入分母不剔除"
    )
    signals = {
        "date": sig_date.isoformat(),
        "n": int(len(univ)),
        "p_ge_0.6": int(p_ge_mask.sum()),
        "PRIMARY_n": int(primary_mask.sum()),
        "S3_n": int(s3_mask.sum()),
        "S1_n": int(s1_mask.sum()),
        "b20": b20,
        "p_up": p_up,
        "universe_note": universe_note,
        "signals": sig_list,
    }
    with open(sig_path, "w", encoding="utf-8") as f:
        json.dump(signals, f, ensure_ascii=False, indent=2)

    # mkt_features_updated.parquet：历史 + 新日（供 job 上传回 sp-data-v3，保持自检重叠窗口不枯竭）
    new_vals = {"date": sig_date}
    for f in MKT_FEATS:
        new_vals[f] = float(mkt_vals[f])
    if "mkt_turnover" in hist.columns:
        new_vals["mkt_turnover"] = float(mkt_daily.loc[sig_ts, "mkt_turnover"])
    new_vals["date"] = date_value_like(sample, sig_date)
    cols = [c for c in hist.columns if c != "_key"]
    row_map = {}
    for c in cols:
        if c == "date":
            row_map[c] = new_vals["date"]
        elif c in new_vals:
            row_map[c] = new_vals[c]
        else:
            warn(f"mkt_features.parquet 含本文件无法生成的列 {c}，新日该列置空")
            row_map[c] = np.nan
    new_df = pd.DataFrame([row_map], columns=cols)
    out = pd.concat([hist[cols], new_df], ignore_index=True)
    out["_k"] = normalize_date_key(out["date"]).to_numpy()
    out = out.drop_duplicates(subset=["_k"], keep="last")
    out = out.sort_values("_k")
    out = out.drop(columns=["_k"])
    for c in cols:
        if c == "date":
            continue
        try:
            out[c] = out[c].astype(hist[c].dtype)
        except (TypeError, ValueError):
            warn(f"列 {c} 无法保持原 dtype（{hist[c].dtype}），保持 {out[c].dtype}")
    out.to_parquet(mkt_out_path, index=False)

    summary = {
        "date": sig_date.isoformat(),
        "model_version": art["version"],
        "model_sha256": sha,
        "n": int(len(univ)),
        "p_ge_0.6": int(p_ge_mask.sum()),
        "p_max": float(np.max(p)) if p.size else None,
        "PRIMARY_n": int(primary_mask.sum()),
        "S3_n": int(s3_mask.sum()),
        "S1_n": int(s1_mask.sum()),
        "b20": b20,
        "p_up": p_up,
        "mkt": mkt_vals,
        "selfcheck": {
            "dates": [str(pd.Timestamp(d).date().isoformat()) for d in check_dates],
            "max_abs_diff": float(max_diff),
            "tol": SELFCHECK_TOL,
            "pass": True,
        },
        "universe_note": universe_note,
        "rank_pool_note": (
            f"serve 的 rank 截面池为 bars+amt20（bars>={BARS_MIN} 且 amt20>={AMT20_MIN:.0f}）；"
            "train 池另要求 tradable 与 labelA/labelB 非空。服务时标签与次日开盘未知，"
            "属固有口径差异，已披露；以验收测试（2026-11-20 打分对照 p>=0.6=31）仲裁。"
        ),
        "mkt_feedback_note": (
            "新日市场特征写入 mkt_features_updated.parquet 并回写后，"
            "将成为后续单日构建自检的未来参照。"
        ),
        "outputs": {
            "pred": os.path.basename(pred_path),
            "signals": os.path.basename(sig_path),
            "mkt_features_updated": os.path.basename(mkt_out_path),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    log("P4_BUILD_DAY OK")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
