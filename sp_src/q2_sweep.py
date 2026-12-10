#!/usr/bin/env python3
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent

YEARS = (2022, 2023, 2024, 2025, 2026)

PRED_COLUMNS = ["thscode", "date", "y", "yA", "p", "rank_pct"]
LABEL_COLUMNS = ["thscode", "date", "retA3"]

P_THRESHOLDS = (0.60, 0.65, 0.70, 0.75, 0.80)
RANK_TOP_FRACTIONS = (
    ("0.5pct", 0.005),
    ("1pct", 0.010),
    ("2pct", 0.020),
)

MATCH_RATE_REQUIRED = 0.999
LABEL_NAN_MAX_RATIO = 0.01


def abort(message):
    print(f"Q2 ABORT: {message}", flush=True)
    raise SystemExit(1)


def finite_float_or_none(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def safe_mean(series):
    if len(series) == 0:
        return None
    try:
        value = series.mean()
    except (TypeError, ValueError):
        return None
    return finite_float_or_none(value)


def normalize_date_column(frame, source):
    try:
        parsed = pd.to_datetime(frame["date"], errors="coerce")
        timezone = parsed.dt.tz
    except Exception as exc:
        abort(f"cannot parse date column from {source}: {exc}")

    if timezone is not None:
        parsed = parsed.dt.tz_localize(None)

    normalized = parsed.dt.normalize()
    invalid_count = int(normalized.isna().sum())
    if invalid_count:
        abort(
            f"{source} contains {invalid_count} invalid dates; "
            f"valid dates are required for joins"
        )
    frame["date"] = normalized


def normalize_code_column(frame, source):
    frame["thscode"] = (
        frame["thscode"]
        .astype("string")
        .str.strip()
        .str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    )
    null_count = int(frame["thscode"].isna().sum())
    if null_count:
        abort(f"{source} contains {null_count} null thscode values")


def validate_binary_label(frame, column):
    try:
        numeric = pd.to_numeric(frame[column], errors="coerce")
    except Exception as exc:
        abort(f"cannot validate {column} labels: {exc}")

    missing_count = int(numeric.isna().sum())
    if missing_count:
        abort(
            f"{column} contains {missing_count} missing or non-numeric labels; "
            "complete finite 0/1 labels are required"
        )

    try:
        finite_mask = numeric.map(lambda value: math.isfinite(float(value)))
    except (TypeError, ValueError) as exc:
        abort(f"cannot validate finite {column} labels: {exc}")

    if not bool(finite_mask.all()):
        abort(f"{column} contains non-finite labels; finite 0/1 labels are required")

    invalid_count = int((~numeric.isin([0, 1])).sum())
    if invalid_count:
        abort(
            f"{column} contains {invalid_count} labels outside 0/1; "
            "finite 0/1 labels are required"
        )

    frame[column] = numeric


def assert_prediction_row_count(frame, expected_total_n, join_name):
    actual_total_n = int(len(frame))
    if actual_total_n != expected_total_n:
        abort(
            f"{join_name} left join changed prediction row count: "
            f"expected {expected_total_n}, got {actual_total_n}"
        )


def read_predictions():
    frames = []
    for year in YEARS:
        path = ROOT / f"predE11_{year}.parquet"
        if not path.is_file():
            abort(f"missing prediction file: {path}")

        frame = pd.read_parquet(path, columns=PRED_COLUMNS)
        normalize_date_column(frame, str(path))
        normalize_code_column(frame, str(path))
        frames.append(frame)

    predictions = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    duplicate_count = int(
        predictions.duplicated(subset=["thscode", "date"], keep=False).sum()
    )
    if duplicate_count:
        abort(
            f"concatenated predictions contain {duplicate_count} rows with "
            "duplicate (thscode, date) keys"
        )

    return predictions


def read_market_direction():
    path = ROOT / "pred_mktdir.parquet"
    if not path.is_file():
        abort(f"missing market-direction file: {path}")

    frame = pd.read_parquet(path, columns=["date", "p_up"])
    normalize_date_column(frame, str(path))
    if frame["date"].duplicated().any():
        abort(f"{path} contains duplicate dates")
    return frame


def read_market_features():
    path = ROOT / "data" / "mkt_features.parquet"
    if not path.is_file():
        abort(f"missing market-feature file: {path}")

    frame = pd.read_parquet(path, columns=["date", "mkt_breadth20"])
    frame = frame.rename(columns={"mkt_breadth20": "b20"})
    normalize_date_column(frame, str(path))
    if frame["date"].duplicated().any():
        abort(f"{path} contains duplicate dates")
    return frame[["date", "b20"]]


def read_labels():
    path = ROOT / "data" / "labels_h.parquet"
    if not path.is_file():
        abort(f"missing labels file: {path}")

    frame = pd.read_parquet(path, columns=LABEL_COLUMNS)
    normalize_date_column(frame, str(path))
    normalize_code_column(frame, str(path))

    duplicate_count = int(
        frame.duplicated(subset=["thscode", "date"], keep=False).sum()
    )
    if duplicate_count:
        abort(
            f"{path} contains {duplicate_count} rows with duplicate "
            "(thscode, date) keys"
        )

    frame["retA3"] = pd.to_numeric(frame["retA3"], errors="coerce")
    return frame


def cell_stats(cell_name, selected, total_n):
    annual = {}
    for year in YEARS:
        year_rows = selected.loc[selected["_year"].eq(year)]
        annual[str(year)] = {
            "n": int(len(year_rows)),
            "absolute_win_rate": safe_mean(year_rows["yA"]),
        }

    n = int(len(selected))
    return {
        "cell": cell_name,
        "n": n,
        "absolute_win_rate": safe_mean(selected["yA"]),
        "xs_win_rate": safe_mean(selected["y"]),
        "coverage": float(n / total_n) if total_n else 0.0,
        "signal_days": int(selected["date"].nunique()),
        "mean_net_return": safe_mean(selected["net"]),
        "annual_absolute_win_rates": annual,
    }


def print_summary(cells):
    header = [
        "cell",
        "n",
        "absolute_win_rate",
        "xs_win_rate",
        "coverage",
        "signal_days",
        "mean_net_return",
    ]
    for year in YEARS:
        header.extend([f"{year}_absolute_win_rate", f"{year}_n"])

    print(",".join(header), flush=True)

    def fmt_rate(value):
        if value is None:
            return "NA"
        return f"{value:.6f}"

    for cell in cells:
        row = [
            cell["cell"],
            str(cell["n"]),
            fmt_rate(cell["absolute_win_rate"]),
            fmt_rate(cell["xs_win_rate"]),
            fmt_rate(cell["coverage"]),
            str(cell["signal_days"]),
            fmt_rate(cell["mean_net_return"]),
        ]
        for year in YEARS:
            annual = cell["annual_absolute_win_rates"][str(year)]
            row.extend([fmt_rate(annual["absolute_win_rate"]), str(annual["n"])])
        print(",".join(row), flush=True)


def write_json_atomic(result, output_path):
    temp_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(
                result,
                handle,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, output_path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass


def main():
    predictions = read_predictions()
    total_n = int(len(predictions))
    if total_n == 0:
        abort("prediction data is empty after concatenation")

    market_direction = read_market_direction()
    market_features = read_market_features()

    predictions = predictions.merge(
        market_direction,
        on="date",
        how="left",
        sort=False,
        validate="many_to_one",
    )
    assert_prediction_row_count(
        predictions, total_n, "market-direction"
    )

    predictions = predictions.merge(
        market_features,
        on="date",
        how="left",
        sort=False,
        validate="many_to_one",
    )
    assert_prediction_row_count(
        predictions, total_n, "market-feature"
    )

    del market_direction, market_features
    gc.collect()

    for column in ("b20", "p_up"):
        missing_count = int(predictions[column].isna().sum())
        print(
            f"Q2 join NaN check: {column}={missing_count}/{total_n}",
            flush=True,
        )
        if missing_count:
            abort(f"{column} contains NaN after the required date joins")

    labels = read_labels()
    predictions = predictions.merge(
        labels,
        on=["thscode", "date"],
        how="left",
        sort=False,
        validate="many_to_one",
    )
    assert_prediction_row_count(
        predictions, total_n, "labels_h"
    )

    del labels
    gc.collect()
    predictions = predictions.drop(columns=["thscode"])

    ret_nan_count = int(predictions["retA3"].isna().sum())
    ret_nan_ratio = float(ret_nan_count / total_n)
    print(
        "Q2 labels_h join retA3 NaN ratio: "
        f"{ret_nan_ratio:.8f} ({ret_nan_count}/{total_n})",
        flush=True,
    )
    if ret_nan_ratio > LABEL_NAN_MAX_RATIO:
        abort(
            f"retA3 NaN ratio {ret_nan_ratio:.8f} exceeds "
            f"{LABEL_NAN_MAX_RATIO:.8f}"
        )

    validate_binary_label(predictions, "yA")
    validate_binary_label(predictions, "y")

    evaluation_mask = (
        predictions["retA3"].notna()
        & predictions["yA"].notna()
        & predictions["y"].notna()
    )
    eval_n = int(evaluation_mask.sum())
    if eval_n == 0:
        abort("the complete non-missing evaluation sample is empty")

    evaluation_predictions = predictions.loc[evaluation_mask].copy()

    match_strict = float(
        (
            evaluation_predictions["yA"]
            == (evaluation_predictions["retA3"] > 0.0015)
        ).mean()
    )
    match_zero = float(
        (
            evaluation_predictions["yA"]
            == (evaluation_predictions["retA3"] > 0)
        ).mean()
    )

    print(
        "Q2 label agreement yA == (retA3 > 0.0015): "
        f"{match_strict:.9f}",
        flush=True,
    )
    print(
        "Q2 label agreement yA == (retA3 > 0): "
        f"{match_zero:.9f}",
        flush=True,
    )

    if match_strict >= MATCH_RATE_REQUIRED:
        cost_convention = "yA=(retA3>0.0015); net=retA3-0.0015"
        evaluation_predictions["net"] = evaluation_predictions["retA3"] - 0.0015
    elif match_zero >= MATCH_RATE_REQUIRED:
        cost_convention = "yA=(retA3>0); net=retA3 (fee already deducted)"
        evaluation_predictions["net"] = evaluation_predictions["retA3"]
    else:
        abort(
            "neither label convention reaches the required "
            f"{MATCH_RATE_REQUIRED:.3%} agreement rate"
        )

    print(f"Q2 adopted cost convention: {cost_convention}", flush=True)

    evaluation_predictions["_year"] = (
        evaluation_predictions["date"].dt.year.astype("int16")
    )

    high_indicator = (
        predictions["rank_pct"].ge(0.99).fillna(False).astype(bool)
    )
    low_indicator = (
        predictions["rank_pct"].le(0.01).fillna(False).astype(bool)
    )
    share_high = float(high_indicator.mean())
    share_low = float(low_indicator.mean())

    rank_valid = evaluation_predictions[["p", "rank_pct"]].dropna()
    rank_valid_n = int(len(rank_valid))
    rank_corr = (
        float(
            rank_valid["p"].corr(
                rank_valid["rank_pct"], method="pearson"
            )
        )
        if rank_valid_n
        else float("nan")
    )

    print(
        "Q2 rank_pct direction shares: "
        f"share(rank_pct>=0.99)={share_high:.8f}, "
        f"share(rank_pct<=0.01)={share_low:.8f}, "
        f"corr(p,rank_pct)={rank_corr:.8f}",
        flush=True,
    )

    if not math.isfinite(rank_corr):
        abort(
            "rank_pct direction could not be validated: "
            f"corr(p,rank_pct)={rank_corr:.8f} "
            f"(valid p/rank_pct pairs={rank_valid_n})"
        )
    if rank_corr > 0.5:
        rank_direction = "high"
        print(
            "Q2 rank_pct direction: top uses rank_pct >= percentile",
            flush=True,
        )
    elif rank_corr < -0.5:
        rank_direction = "low"
        print(
            "Q2 rank_pct direction: top uses rank_pct <= percentile",
            flush=True,
        )
    else:
        abort(
            "rank_pct direction could not be validated: "
            f"corr(p,rank_pct)={rank_corr:.8f} is not outside "
            "[-0.5, 0.5]"
        )

    all_rows = pd.Series(
        True, index=evaluation_predictions.index, dtype=bool
    )
    breadth_masks = (
        ("none", all_rows),
        ("gt_0.50", evaluation_predictions["b20"].gt(0.50)),
        ("gt_0.55", evaluation_predictions["b20"].gt(0.55)),
    )
    p_up_masks = (
        ("none", all_rows),
        ("ge_0.5", evaluation_predictions["p_up"].ge(0.5)),
        ("ge_0.6", evaluation_predictions["p_up"].ge(0.6)),
    )

    cells = []

    for p_threshold in P_THRESHOLDS:
        p_mask = evaluation_predictions["p"].ge(p_threshold).fillna(False)
        p_name = f"{p_threshold:.2f}"

        for breadth_name, breadth_mask in breadth_masks:
            for p_up_name, p_up_mask in p_up_masks:
                selected_mask = p_mask & breadth_mask & p_up_mask
                selected = evaluation_predictions.loc[selected_mask]
                cell_name = (
                    f"gate_p_ge_{p_name}"
                    f"_b20_{breadth_name}"
                    f"_p_up_{p_up_name}"
                )
                cells.append(cell_stats(cell_name, selected, total_n))

    for fraction_name, fraction in RANK_TOP_FRACTIONS:
        if rank_direction == "high":
            cutoff = 1.0 - fraction
            selected_mask = (
                evaluation_predictions["rank_pct"].ge(cutoff).fillna(False)
            )
        else:
            cutoff = fraction
            selected_mask = (
                evaluation_predictions["rank_pct"].le(cutoff).fillna(False)
            )

        selected = evaluation_predictions.loc[selected_mask]
        cells.append(
            cell_stats(f"rank_top_{fraction_name}", selected, total_n)
        )

    if len(cells) != 48:
        abort(f"internal grid-size error: expected 48 cells, got {len(cells)}")

    result = {
        "total_n": total_n,
        "total_days": int(predictions["date"].nunique()),
        "cost_convention": cost_convention,
        "match_rates": {
            "yA_eq_retA3_gt_0.0015": match_strict,
            "yA_eq_retA3_gt_0": match_zero,
        },
        "eval_n": eval_n,
        "rank_direction": rank_direction,
        "rank_corr": rank_corr,
        "cells": cells,
    }

    output_path = ROOT / "q2_results.json"
    write_json_atomic(result, output_path)

    print_summary(cells)
    print("Q2 DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Q2 ABORT: {type(exc).__name__}: {exc}", flush=True)
        raise SystemExit(1)
