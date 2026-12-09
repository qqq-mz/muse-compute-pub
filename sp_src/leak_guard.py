#!/usr/bin/env python3
"""leak_guard: pre-flight leakage assertions for the stock-predict pipeline.

Born from the 2026-12-07 incident: mkt_features dates were shifted -1 day
(DuckDB epoch_ms()::DATE cuts by UTC, while date_ms is Shanghai-midnight
encoded), so every stock row on day d silently received day d+1's market
state -- a one-day future leak worth ~5pt XS. E2/E5/E6/E8 numbers were
voided. This module turns "check after the run" into "assert before the
run": any failure raises LeakError and the training entry point must abort.

Check classes (each LeakError message is prefixed with its class):
  [alignment]      market-feature dates vs the trading calendar / join keys
  [timing]         feature availability time <= decision day < label start
  [fold_isolation] purged walk-forward embargo between core/cal/test
  [pit]            fundamentals: announcement date <= trade date

Stdlib + pandas only (same env as train_wf11.py). All functions operate on
date-like Series/arrays or small frames; nothing here loads full datasets.
"""
import os
import glob

import pandas as pd


class LeakError(AssertionError):
    """Raised when a leakage assertion fails. Message is prefixed with the
    check class, e.g. '[alignment] ...'."""


def _as_dates(x):
    return pd.to_datetime(pd.Series(list(x))).dt.normalize()


# ---------------------------------------------------------------- alignment
def check_market_alignment(stock_dates, mkt_dates, name="mkt_features"):
    """Market-feature table dates must live exactly on the trading calendar.

    The timezone-shift bug moved every market date -1 calendar day: ~1/5 of
    rows land on Sundays and many land on non-trading days. Both signatures
    are checked: (a) no market date outside the stock trading calendar,
    (b) no market date missing from the calendar beyond a small tolerance
    (the market table is built from the same daily data, so coverage should
    be ~complete over the overlapping range).
    """
    cal = set(_as_dates(stock_dates).dt.date)
    mkt_set = set(_as_dates(mkt_dates).dt.date)
    # Only dates inside the calendar span are evidence: the market table
    # legitimately starts before the first dataset sample (feature warmup)
    # and may end after the last one.
    cal_lo, cal_hi = min(cal), max(cal)
    outside = sorted(d for d in mkt_set - cal if cal_lo <= d <= cal_hi)
    if outside:
        raise LeakError(
            f"[alignment] {name}: {len(outside)}/{len(mkt_set)} market dates are NOT "
            f"trading days (e.g. {outside[:3]}). Signature of a shifted date key "
            f"(UTC/Shanghai cut-day bug). Refusing to train.")
    lo, hi = min(mkt_set), max(mkt_set)
    cal_in_range = {d for d in cal if lo <= d <= hi}
    missing = sorted(cal_in_range - mkt_set)
    if len(missing) > max(2, 0.01 * len(cal_in_range)):
        raise LeakError(
            f"[alignment] {name}: {len(missing)} trading days inside "
            f"[{lo}..{hi}] have no market row (e.g. {missing[:3]}); "
            f"join would silently produce NaN/shifted features.")
    return True


def check_join_dates(df, left_date="date", right_date="mkt_date"):
    """For merges that keep the source date column: joined market rows must
    carry exactly the decision date, never date +/- 1."""
    bad = df[df[left_date] != df[right_date]]
    if len(bad):
        ex = bad.iloc[0]
        raise LeakError(
            f"[alignment] join produced {len(bad)} rows with {right_date} != "
            f"{left_date} (e.g. {left_date}={ex[left_date]}, {right_date}={ex[right_date]}). "
            f"Market features are misaligned by at least one day.")
    return True


def check_market_table(mkt, date_col="date", required_cols=None):
    """Cheap structural sanity of a market-feature frame itself: unique,
    strictly increasing dates, zero weekend dates (A-share never trades
    Sat/Sun -- a -1 day shift puts ~20% of rows on Sunday)."""
    d = _as_dates(mkt[date_col])
    if d.duplicated().any():
        raise LeakError(f"[alignment] market table has duplicated dates "
                        f"({int(d.duplicated().sum())} dup rows).")
    if not d.is_monotonic_increasing:
        raise LeakError("[alignment] market table dates are not strictly increasing.")
    wknd = d[d.dt.weekday >= 5]
    if len(wknd):
        raise LeakError(
            f"[alignment] market table has {len(wknd)} weekend dates "
            f"(e.g. {wknd.iloc[0].date()}); trading days never fall on Sat/Sun -- "
            f"signature of the -1 day timezone shift.")
    if required_cols:
        miss = [c for c in required_cols if c not in mkt.columns]
        if miss:
            raise LeakError(f"[alignment] market table missing columns: {miss}")
    return True


# ------------------------------------------------------------------- timing
def check_feature_label_timing(df, decision="date", feature_avail="feature_avail_date",
                               label_start="label_start_date"):
    """Per-sample timing: every feature must be available no later than the
    decision day, and the label window must start strictly after it."""
    bad_f = df[df[feature_avail] > df[decision]]
    if len(bad_f):
        ex = bad_f.iloc[0]
        raise LeakError(
            f"[timing] {len(bad_f)} samples use features available after the "
            f"decision day (e.g. avail={ex[feature_avail]}, decision={ex[decision]}).")
    bad_l = df[df[label_start] <= df[decision]]
    if len(bad_l):
        ex = bad_l.iloc[0]
        raise LeakError(
            f"[timing] {len(bad_l)} samples have label windows starting on/before "
            f"the decision day (e.g. label_start={ex[label_start]}, decision={ex[decision]}).")
    return True


# ------------------------------------------------------------ fold isolation
def check_fold_isolation(core_max_tpos, cal_start_tpos, cal_max_tpos,
                         test_start_tpos, horizon):
    """Purged walk-forward embargo, in trading-day positions: a sample at
    position p has label window ending at p + horizon, and that end must be
    strictly before the next segment starts (same rule train_wf*.py applies
    row-wise: tpos + H < segment_start)."""
    if not core_max_tpos + horizon < cal_start_tpos:
        raise LeakError(
            f"[fold_isolation] core label windows cross into the calibration "
            f"segment: core_max_tpos({core_max_tpos}) + H({horizon}) !< "
            f"cal_start({cal_start_tpos}).")
    if not cal_max_tpos + horizon < test_start_tpos:
        raise LeakError(
            f"[fold_isolation] calibration label windows cross into the test "
            f"segment: cal_max_tpos({cal_max_tpos}) + H({horizon}) !< "
            f"test_start({test_start_tpos}). Calibration would be fit on test outcomes.")
    return True


def check_fold_boundary_room(cal_start_tpos, test_start_tpos, horizon):
    """Structural version usable at pre-flight (no fold data loaded): the
    embargo must at least fit between segment boundaries."""
    if not cal_start_tpos + horizon < test_start_tpos:
        raise LeakError(
            f"[fold_isolation] no room for a {horizon}-day embargo between "
            f"cal_start({cal_start_tpos}) and test_start({test_start_tpos}).")
    if not cal_start_tpos < test_start_tpos:
        raise LeakError("[fold_isolation] cal_start must precede test_start.")
    return True


# ---------------------------------------------------------------------- pit
def check_point_in_time(df, announce="announce_date", trade="date"):
    """Fundamentals may only be used on/after their announcement date
    (point-in-time). Any row with announce_date > trade date is a leak."""
    bad = df[df[announce] > df[trade]]
    if len(bad):
        ex = bad.iloc[0]
        raise LeakError(
            f"[pit] {len(bad)} rows use fundamentals before announcement "
            f"(e.g. announce={ex[announce]}, trade={ex[trade]}). "
            f"Align on announcement date, not period end.")
    return True


# ------------------------------------------------------------- E11 preflight
def preflight_e11(here, horizon, mkt_cols):
    """Gate run by train_wf11.driver() before any fold is launched.
    Lightweight: reads mkt_features.parquet whole (2,427 rows) and only the
    date column of a few by_year3 partition files as the reference calendar.
    Raises LeakError on the first failed check."""
    import datetime as dt

    mkt_path = os.path.join(here, "data/mkt_features.parquet")
    mkt = pd.read_parquet(mkt_path)
    mkt["date"] = pd.to_datetime(mkt["date"])
    check_market_table(mkt, required_cols=list(mkt_cols))

    # Reference trading calendar from stock partitions (date column only).
    files = sorted(glob.glob(os.path.join(here, "data/by_year3/y=*/*.parquet")))
    if files:
        cal_dates = []
        for f in files:
            cal_dates.extend(pd.read_parquet(f, columns=["date"])["date"].tolist())
        check_market_alignment(cal_dates, mkt["date"])
    else:
        print("leak_guard: WARNING no by_year3 files found; calendar-subset "
              "check skipped (weekend/monotonic checks already passed)", flush=True)

    # Fold boundary arithmetic for every planned test year (same tpos math
    # as train_wf11.one()).
    days = sorted(mkt["date"].dt.date)
    tpos = {d: i for i, d in enumerate(days)}
    for year in (2022, 2023, 2024, 2025, 2026):
        cal_day = dt.date(year - 1, 7, 1)
        cal_start = tpos[cal_day] if cal_day in tpos else \
            min(p for d, p in tpos.items() if d >= cal_day)
        test_start = min(p for d, p in tpos.items() if d >= dt.date(year, 1, 1))
        check_fold_boundary_room(cal_start, test_start, horizon)
    print(f"leak_guard: E11 preflight PASS (H={horizon}, "
          f"mkt rows={len(mkt)}, folds 2022-2026 boundary room OK)", flush=True)
    return True


if __name__ == "__main__":
    print("leak_guard module: import and call the check_* functions, or "
          "preflight_e11(here, H, MKT_COLS) from a training entry point.")
