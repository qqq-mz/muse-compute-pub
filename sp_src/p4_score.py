"""
P4 前瞻纸面信号评分。

冻结口径：主评价为 open(t+1) -> close(t+3)，使用调整后价格并扣除
EXEC_COST；信号阈值、H=3、不可成交阈值及信号单元定义不得修改。

设计如此：任一信号股缺 t+3 收盘价，或其 t+3 未对齐 daily_k_full 市场
交易日历时，整个信号日 SKIP 延期（pending，不落盘、不进入评分分母）。
t+3 对齐以市场交易日历 exact 字段（exact_date_ms_t3 / exact_close_t3）
为准，不使用逐股 LEAD 第 3 根 bar。

ret_close/win_close 仅保留为诊断输出，不属于 P4_prereg 口径，不得对外
宣传为胜率。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


# 冻结常量：信号阈值及成交口径来自 P4_prereg.md §2/§3，不得调参。
SIGNAL_P_THRESHOLD = 0.6
BREADTH20_THRESHOLD = 0.5
UNTRADABLE_GAP = 0.098
EXEC_COST = 0.0015
HARD_MIN_SIGNAL_DATE = date(2026, 12, 7)  # P4_prereg.md §5
FORWARD_DAYS = 3  # 冻结模型 payload 的 H=3
SELF_CHECK_TOL = 1e-6  # P4_prereg.md §3 自检要求：max abs diff < 1e-6
DEFAULT_MEM_FLOOR_MB = 1500  # 步 B 参数约定

# 训练 labelXS 的冻结 universe 过滤口径。
MIN_BARS = 250
MIN_AMT20 = 3e7

DAILY_PATH = Path("data/daily_k_full.parquet")
ADJUSTMENT_PATH = Path("data/adjustment_factors.parquet")
LABELS_PATH = Path("data/labels_h.parquet")

VALID_UNITS = {"PRIMARY", "S3", "S1"}


class P4Error(Exception):
    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code


def parse_cli_date(text: str) -> date:
    try:
        if len(text) != 10 or text[4] != "-" or text[7] != "-":
            raise ValueError
        value = date.fromisoformat(text)
        if value.isoformat() != text:
            raise ValueError
        return value
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--date 必须是合法的 YYYY-MM-DD，收到 {text!r}"
        ) from exc


def nonnegative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"必须是整数，收到 {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("必须大于等于 0")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P4 前瞻纸面信号评分")
    parser.add_argument(
        "--date",
        type=parse_cli_date,
        default=None,
        help="只评指定信号日；默认评全部到期且未评的信号日",
    )
    parser.add_argument(
        "--signals",
        type=Path,
        default=Path("forward_signals.jsonl"),
        help="信号 JSONL 路径，默认 forward_signals.jsonl",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("forward_scores.jsonl"),
        help="评分 JSONL 路径，默认 forward_scores.jsonl",
    )
    parser.add_argument(
        "--mem-floor-mb",
        type=nonnegative_int,
        default=DEFAULT_MEM_FLOOR_MB,
        help="最低可用内存 MB，默认 1500",
    )
    parser.add_argument(
        "--allow-low-mem",
        action="store_true",
        help="可用内存低于下限时仍继续执行",
    )
    parser.add_argument(
        "--allow-pre-floor",
        action="store_true",
        default=False,
        help="仅供硬下限前验收使用：跳过信号日硬下限检查",
    )
    return parser.parse_args()


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复 JSON 键 {key!r}")
        result[key] = value
    return result


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(
                    line, object_pairs_hook=reject_duplicate_json_keys
                )
            except (json.JSONDecodeError, ValueError) as exc:
                raise P4Error(
                    f"{path} 第 {line_no} 行不是合法 JSONL：{exc}"
                ) from exc
            if not isinstance(value, dict):
                raise P4Error(f"{path} 第 {line_no} 行必须是 JSON 对象")
            rows.append(value)
    return rows


def parse_signal_date(value: Any, context: str) -> date:
    if not isinstance(value, str) or len(value) != 10:
        raise P4Error(f"{context} 的 date 必须是 YYYY-MM-DD", 2)
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise P4Error(f"{context} 的 date 非法：{value!r}", 2) from exc
    if parsed.isoformat() != value:
        raise P4Error(f"{context} 的 date 非法：{value!r}", 2)
    return parsed


def finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise P4Error(f"{context} 必须是有限数值")
    result = float(value)
    if not math.isfinite(result):
        raise P4Error(f"{context} 必须是有限数值")
    return result


def validate_signals(
    rows: list[dict[str, Any]],
    signals_path: Path,
    allow_pre_floor: bool = False,
) -> list[dict[str, Any]]:
    required = {"date", "thscode", "p", "unit", "b20", "p_up"}
    signals: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    canonical: dict[tuple[str, str], tuple[float, float, float]] = {}
    stock_units: dict[tuple[str, str], str] = {}
    date_market_values: dict[str, tuple[float, float]] = {}

    for line_no, raw in enumerate(rows, 1):
        context = f"{signals_path} 第 {line_no} 行"
        missing = required.difference(raw)
        if missing:
            raise P4Error(f"{context} 缺少字段：{sorted(missing)}")

        signal_date = parse_signal_date(raw["date"], context)
        if not allow_pre_floor and signal_date < HARD_MIN_SIGNAL_DATE:
            raise P4Error(
                f"{context} 的信号日 {signal_date.isoformat()} 早于硬下限 "
                f"{HARD_MIN_SIGNAL_DATE.isoformat()}（P4_prereg.md §5）",
                2,
            )

        code = raw["thscode"]
        if not isinstance(code, str) or not code.strip():
            raise P4Error(f"{context} 的 thscode 必须是非空字符串")
        code = code.strip()

        unit = raw["unit"]
        if unit not in VALID_UNITS:
            raise P4Error(f"{context} 的 unit 非法：{unit!r}")

        p = finite_float(raw["p"], f"{context} 的 p")
        b20 = finite_float(raw["b20"], f"{context} 的 b20")
        p_up = finite_float(raw["p_up"], f"{context} 的 p_up")

        if not 0.0 <= p <= 1.0:
            raise P4Error(f"{context} 的 p 超出概率范围")
        if not 0.0 <= b20 <= 1.0:
            raise P4Error(f"{context} 的 b20 超出比例范围")
        if not 0.0 <= p_up <= 1.0:
            raise P4Error(f"{context} 的 p_up 超出概率范围")
        if p < SIGNAL_P_THRESHOLD:
            raise P4Error(
                f"{context} 的 p={p} 小于冻结阈值 {SIGNAL_P_THRESHOLD}"
            )

        if unit == "PRIMARY":
            valid_unit = (
                p_up >= BREADTH20_THRESHOLD
                and b20 > BREADTH20_THRESHOLD
            )
        elif unit == "S3":
            valid_unit = (
                p_up >= BREADTH20_THRESHOLD
                and b20 <= BREADTH20_THRESHOLD
            )
        else:
            valid_unit = p_up < BREADTH20_THRESHOLD

        if not valid_unit:
            raise P4Error(
                f"{context} 的 unit={unit} 与冻结信号条件不一致"
            )

        key = (signal_date.isoformat(), code, unit)
        if key in seen:
            raise P4Error(f"{context} 重复信号键：{key}")
        seen.add(key)

        stock_key = (signal_date.isoformat(), code)
        if stock_key in stock_units:
            if stock_units[stock_key] != unit:
                raise P4Error(
                    f"{context} 同一 date+thscode 出现在多个单元："
                    f"{stock_key} units={stock_units[stock_key]},{unit}"
                )
            values = (p, b20, p_up)
            if canonical[stock_key] != values:
                raise P4Error(
                    f"{context} 同一 date+thscode 的 p/b20/p_up 不一致："
                    f"{stock_key}"
                )
        else:
            stock_units[stock_key] = unit
            canonical[stock_key] = (p, b20, p_up)

        # 同日 b20/p_up 是市场级横截面量，同一天所有信号必须精确一致。
        date_key = signal_date.isoformat()
        if date_key in date_market_values:
            existing_b20, existing_p_up = date_market_values[date_key]
            if b20 != existing_b20 or p_up != existing_p_up:
                raise P4Error(
                    f"{context} 同一 date 的 b20/p_up 不一致："
                    f"date={date_key} "
                    f"已有=({existing_b20},{existing_p_up}) "
                    f"当前=({b20},{p_up})"
                )
        else:
            date_market_values[date_key] = (b20, p_up)

        signals.append(
            {
                "date": signal_date.isoformat(),
                "thscode": code,
                "p": p,
                "unit": unit,
                "b20": b20,
                "p_up": p_up,
            }
        )

    return signals


def load_existing_score_keys(scores_path: Path) -> set[tuple[str, str, str]]:
    if not scores_path.exists():
        return set()
    if not scores_path.is_file():
        raise P4Error(f"{scores_path} 存在但不是普通文件")

    rows = read_jsonl(scores_path)
    keys: set[tuple[str, str, str]] = set()
    for line_no, row in enumerate(rows, 1):
        context = f"{scores_path} 第 {line_no} 行"
        missing = {"date", "thscode", "unit"}.difference(row)
        if missing:
            raise P4Error(f"{context} 缺少字段：{sorted(missing)}")
        signal_date = parse_signal_date(row["date"], context)
        code = row["thscode"]
        unit = row["unit"]
        if not isinstance(code, str) or not code.strip():
            raise P4Error(f"{context} 的 thscode 必须是非空字符串")
        if unit not in VALID_UNITS:
            raise P4Error(f"{context} 的 unit 非法：{unit!r}")
        key = (signal_date.isoformat(), code.strip(), unit)
        if key in keys:
            raise P4Error(f"{context} 存在重复评分键：{key}")
        keys.add(key)
    return keys


def available_memory_mb() -> float | None:
    candidates: list[float] = []

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    candidates.append(float(line.split()[1]) / 1024.0)
                    break
    except (OSError, ValueError, IndexError):
        pass

    try:
        maximum = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        current = Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip()
        if maximum != "max":
            candidates.append(
                max(0.0, (int(maximum) - int(current)) / (1024.0 * 1024.0))
            )
    except (OSError, ValueError):
        pass

    return min(candidates) if candidates else None


def enforce_memory_floor(floor_mb: int, allow_low_mem: bool) -> None:
    available = available_memory_mb()
    if available is None:
        message = "无法读取系统可用内存"
        if not allow_low_mem:
            raise P4Error(f"{message}；如确认可继续请使用 --allow-low-mem", 2)
        print(f"P4_SCORE WARN LOW_MEMORY {message}，按允许继续")
        return

    if available < floor_mb:
        message = (
            f"可用内存 {available:.0f} MB 低于下限 {floor_mb} MB"
        )
        if not allow_low_mem:
            raise P4Error(
                f"{message}；如确认可继续请使用 --allow-low-mem", 2
            )
        print(f"P4_SCORE WARN LOW_MEMORY {message}，按允许继续")
    else:
        print(f"P4_SCORE MEM_OK available_mb={available:.0f} floor_mb={floor_mb}")


def shanghai_day_bounds(value: date) -> tuple[int, int]:
    start = pd.Timestamp(value, tz="Asia/Shanghai").tz_convert("UTC")
    end = start + pd.Timedelta(days=1)
    return int(start.value // 1_000_000), int(end.value // 1_000_000)


def ms_to_shanghai_date(value: Any) -> date:
    return (
        pd.to_datetime(int(value), unit="ms", utc=True)
        .tz_convert("Asia/Shanghai")
        .date()
    )


def fetch_market_future_dates(
    conn: duckdb.DuckDBPyConnection,
    signal_date: date,
) -> tuple[int | None, int | None]:
    _, end_ms = shanghai_day_bounds(signal_date)
    rows = conn.execute(
        """
            SELECT DISTINCT date_ms
            FROM read_parquet(?)
            WHERE date_ms >= ?
            ORDER BY date_ms
            LIMIT 3
        """,
        [str(DAILY_PATH), end_ms],
    ).fetchall()

    expected_t1 = int(rows[0][0]) if len(rows) >= 1 else None
    expected_t3 = int(rows[2][0]) if len(rows) >= 3 else None
    return expected_t1, expected_t3


def find_amount_column(conn: duckdb.DuckDBPyConnection) -> str:
    probe = conn.execute(
        "SELECT * FROM read_parquet(?) LIMIT 0", [str(DAILY_PATH)]
    )
    columns = [str(item[0]) for item in probe.description]
    lookup = {column.lower(): column for column in columns}
    # daily_k_full 冻结 schema 的成交额列名为 turnover（置于首位），
    # 其余候选仅作兼容 fallback。
    for candidate in (
        "turnover",
        "amount",
        "amt",
        "turnover_amount",
        "turnover_value",
    ):
        if candidate in lookup:
            return lookup[candidate]
    raise P4Error(
        f"daily_k_full 缺少成交额字段；实际字段={columns}"
    )


def fetch_lead_rows(
    conn: duckdb.DuckDBPyConnection,
    signal_date: date,
    expected_t1_ms: int | None = None,
    expected_t3_ms: int | None = None,
) -> pd.DataFrame:
    if expected_t1_ms is None or expected_t3_ms is None:
        fetched_t1, fetched_t3 = fetch_market_future_dates(conn, signal_date)
        if expected_t1_ms is None:
            expected_t1_ms = fetched_t1
        if expected_t3_ms is None:
            expected_t3_ms = fetched_t3

    start_ms, end_ms = shanghai_day_bounds(signal_date)
    amount_column = find_amount_column(conn)

    # LEAD 保留每股实际下一/第三根 bar，仅作诊断；t+3 是否对齐一律以
    # exact_t1/exact_t3（daily_k_full 全市场交易日历）连接结果为准。
    sql = f"""
        WITH daily AS (
            SELECT
                thscode,
                date_ms,
                open_price,
                close_price,
                "{amount_column}" AS amount
            FROM read_parquet(?)
        ),
        pre_signal AS (
            SELECT *
            FROM daily
            WHERE date_ms < ?
        ),
        expected AS (
            SELECT
                CAST(? AS BIGINT) AS expected_date_ms_t1,
                CAST(? AS BIGINT) AS expected_date_ms_t3
        ),
        metrics AS (
            SELECT
                *,
                COUNT(*) OVER (
                    PARTITION BY thscode
                    ORDER BY date_ms
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS bars,
                AVG(amount) OVER (
                    PARTITION BY thscode
                    ORDER BY date_ms
                    ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
                ) AS amt20
            FROM pre_signal
        ),
        ordered AS (
            SELECT
                thscode,
                date_ms,
                open_price,
                close_price,
                LEAD(open_price, 1) OVER (
                    PARTITION BY thscode ORDER BY date_ms
                ) AS open_t1,
                LEAD(date_ms, 1) OVER (
                    PARTITION BY thscode ORDER BY date_ms
                ) AS date_ms_t1,
                LEAD(close_price, {FORWARD_DAYS}) OVER (
                    PARTITION BY thscode ORDER BY date_ms
                ) AS close_t3,
                LEAD(date_ms, {FORWARD_DAYS}) OVER (
                    PARTITION BY thscode ORDER BY date_ms
                ) AS date_ms_t3
            FROM daily
        ),
        signal_rows AS (
            SELECT
                o.*,
                m.bars,
                m.amt20,
                e.expected_date_ms_t1,
                e.expected_date_ms_t3
            FROM ordered o
            JOIN metrics m
              ON o.thscode = m.thscode
             AND o.date_ms = m.date_ms
            CROSS JOIN expected e
            WHERE o.date_ms >= ? AND o.date_ms < ?
        ),
        exact_t1 AS (
            SELECT thscode, date_ms, open_price
            FROM daily
            WHERE date_ms = CAST(? AS BIGINT)
        ),
        exact_t3 AS (
            SELECT thscode, date_ms, close_price
            FROM daily
            WHERE date_ms = CAST(? AS BIGINT)
        )
        SELECT
            s.thscode,
            s.date_ms,
            s.open_price,
            s.close_price AS close_t,
            s.open_t1,
            s.date_ms_t1,
            s.close_t3,
            s.date_ms_t3,
            s.expected_date_ms_t1,
            s.expected_date_ms_t3,
            t1.date_ms AS exact_date_ms_t1,
            t1.open_price AS exact_open_t1,
            t3.date_ms AS exact_date_ms_t3,
            t3.close_price AS exact_close_t3,
            s.bars,
            s.amt20
        FROM signal_rows s
        LEFT JOIN exact_t1 t1
          ON s.thscode = t1.thscode
         AND s.expected_date_ms_t1 = t1.date_ms
        LEFT JOIN exact_t3 t3
          ON s.thscode = t3.thscode
         AND s.expected_date_ms_t3 = t3.date_ms
        ORDER BY s.thscode, s.date_ms
    """
    params = [
        str(DAILY_PATH),
        end_ms,
        expected_t1_ms,
        expected_t3_ms,
        start_ms,
        end_ms,
        expected_t1_ms,
        expected_t3_ms,
    ]
    return conn.execute(sql, params).df()


def previous_window_start(
    conn: duckdb.DuckDBPyConnection, signal_date: date
) -> int:
    start_ms, _ = shanghai_day_bounds(signal_date)
    value = conn.execute(
        "SELECT MAX(date_ms) FROM read_parquet(?) WHERE date_ms < ?",
        [str(DAILY_PATH), start_ms],
    ).fetchone()[0]
    return start_ms if value is None else int(value)


def fetch_adjustment_window(
    conn: duckdb.DuckDBPyConnection,
    window_start_ms: int,
    max_d3_ms: int,
) -> pd.DataFrame:
    # 每股额外保留窗口前最近一行，保证局部调整链与完整逐股 ret 序列等价。
    sql = """
        WITH anchors AS (
            SELECT
                thscode,
                date_ms,
                open_price,
                close_price,
                ROW_NUMBER() OVER (
                    PARTITION BY thscode ORDER BY date_ms DESC
                ) AS rn
            FROM read_parquet(?)
            WHERE date_ms < ?
        )
        SELECT thscode, date_ms, open_price, close_price
        FROM anchors
        WHERE rn = 1
        UNION ALL
        SELECT thscode, date_ms, open_price, close_price
        FROM read_parquet(?)
        WHERE date_ms >= ? AND date_ms <= ?
        ORDER BY thscode, date_ms
    """
    params = [
        str(DAILY_PATH),
        window_start_ms,
        str(DAILY_PATH),
        window_start_ms,
        max_d3_ms,
    ]
    return conn.execute(sql, params).df()


def fetch_adjustment_events(
    conn: duckdb.DuckDBPyConnection,
    frame: pd.DataFrame,
    needed_codes: set[str],
) -> dict[tuple[str, date], tuple[float, float, float, float]]:
    min_date = min(frame["date"])
    max_date = max(frame["date"])
    start_ms, _ = shanghai_day_bounds(min_date)
    _, end_ms = shanghai_day_bounds(max_date + timedelta(days=1))

    sql = """
        SELECT
            thscode,
            ex_date_ms,
            COALESCE(dividend_per_share, 0.0) AS div,
            COALESCE(per_share_bonus, 0.0) AS bonus,
            COALESCE(allotment_ratio, 0.0) AS ar,
            COALESCE(allotment_price, 0.0) AS ap
        FROM read_parquet(?)
        WHERE ex_date_ms >= ? AND ex_date_ms < ?
        ORDER BY thscode, ex_date_ms
    """
    events_df = conn.execute(sql, [str(ADJUSTMENT_PATH), start_ms, end_ms]).df()
    if events_df.empty:
        return {}

    events_df["thscode"] = events_df["thscode"].astype(str)
    events_df = events_df[events_df["thscode"].isin(needed_codes)].copy()
    if events_df.empty:
        return {}

    events_df["date"] = [
        ms_to_shanghai_date(value)
        for value in events_df["ex_date_ms"].to_numpy()
    ]

    events: dict[
        tuple[str, date], tuple[float, float, float, float]
    ] = {}
    for row in events_df.itertuples(index=False):
        key = (str(row.thscode), row.date)
        if key in events:
            raise P4Error(f"adjustment_factors 存在重复调整事件：{key}")
        values = tuple(
            finite_float(value, f"adjustment_factors {key} 字段")
            for value in (row.div, row.bonus, row.ar, row.ap)
        )
        events[key] = values  # type: ignore[assignment]
    return events


def compute_adjusted_prices(
    frame: pd.DataFrame,
    events: dict[tuple[str, date], tuple[float, float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    ac = np.full(len(frame), np.nan, dtype=float)
    ao = np.full(len(frame), np.nan, dtype=float)

    for code, group in frame.groupby("thscode", sort=False):
        group = group.sort_values("date_ms")
        positions = group.index.to_numpy()
        c = group["close_price"].to_numpy(dtype=float)
        o = group["open_price"].to_numpy(dtype=float)
        dates = group["date"].tolist()

        if len(c) == 0 or not np.isfinite(c).all() or not np.all(c > 0.0):
            raise P4Error(f"股票 {code} 的 close_price 存在非正或非法值")
        if np.isinf(o).any():
            raise P4Error(f"股票 {code} 的 open_price 存在无穷值")

        ret = np.zeros(len(c), dtype=float)
        for i in range(1, len(c)):
            event = events.get((str(code), dates[i]))
            if event is not None:
                div, bonus, ar, ap = event
                denominator = 1.0 + bonus + ar
                if denominator == 0.0:
                    raise P4Error(
                        f"股票 {code} 在 {dates[i]} 的调整分母为零"
                    )
                ex = (c[i - 1] - div + ap * ar) / denominator
                if not math.isfinite(ex):
                    raise P4Error(
                        f"股票 {code} 在 {dates[i]} 的 ex 价格非法"
                    )
                ret[i] = c[i] / ex - 1.0 if ex > 0.0 else c[i] / c[i - 1] - 1.0
            else:
                ret[i] = c[i] / c[i - 1] - 1.0

        if not np.isfinite(ret).all():
            raise P4Error(f"股票 {code} 的调整收益序列存在非法值")

        # 与 build_labels_h.py 同式；局部窗口的 f 只差股票内常数，价格比不受影响。
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            f = np.cumprod(1.0 + ret) / (c / c[0])
            adjusted_close = c * f
            adjusted_open = o * f

        if not np.isfinite(f).all() or not np.isfinite(adjusted_close).all():
            raise P4Error(f"股票 {code} 的调整价格序列存在非法值")
        if not np.isfinite(adjusted_open[np.isfinite(o)]).all():
            raise P4Error(f"股票 {code} 的调整开盘价序列存在非法值")

        ac[positions] = adjusted_close
        ao[positions] = adjusted_open

    return ac, ao


def score_signal_day(
    conn: duckdb.DuckDBPyConnection,
    signal_date: date,
    signals: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, str], float | None],
    list[float],
] | None:
    date_text = signal_date.isoformat()
    expected_t1_ms, expected_t3_ms = fetch_market_future_dates(
        conn, signal_date
    )

    if expected_t3_ms is None:
        print(
            f"P4_SCORE SKIP date={date_text} "
            f"reason=market_calendar_missing_t_plus_3 "
            f"pending=true no_denominator=true "
            f"codes={sorted({signal['thscode'] for signal in signals})}"
        )
        return None
    if expected_t1_ms is None:
        raise P4Error(f"信号日 {date_text} 的市场交易日历内部不一致")

    lead = fetch_lead_rows(
        conn,
        signal_date,
        expected_t1_ms=expected_t1_ms,
        expected_t3_ms=expected_t3_ms,
    )
    if lead.empty:
        raise P4Error(f"daily_k_full 中找不到信号日 {date_text}")

    lead["thscode"] = lead["thscode"].astype(str)
    if lead["thscode"].duplicated().any():
        duplicated = lead.loc[
            lead["thscode"].duplicated(keep=False), "thscode"
        ].unique()
        raise P4Error(
            f"信号日 {date_text} 的 daily_k 存在重复股票记录：{duplicated.tolist()}"
        )
    lead_by_code = lead.set_index("thscode", drop=False)

    pending_t3_codes: list[str] = []
    aligned_t1_codes: set[str] = set()
    open_available_codes: set[str] = set()

    for signal in signals:
        code = signal["thscode"]
        if code not in lead_by_code.index:
            raise P4Error(
                f"信号 {date_text}/{code}/{signal['unit']} 在 daily_k 中没有信号日记录"
            )
        row = lead_by_code.loc[code]

        close_t = row["close_t"]
        if pd.isna(close_t):
            raise P4Error(
                f"信号 {date_text}/{code}/{signal['unit']} 的信号日收盘价缺失"
            )
        if not math.isfinite(float(close_t)) or float(close_t) <= 0.0:
            raise P4Error(
                f"信号 {date_text}/{code}/{signal['unit']} 的信号日收盘价非法"
            )

        # t+3 对齐以市场交易日历 exact 字段为准：若某股仅在 t+1 停牌，
        # 其逐股 LEAD 第 3 根 bar 会落到 t+4，不得据此整日 pending；
        # 只有 t+3 当日无交易记录（exact_date_ms_t3 空或与 expected 不符）、
        # 或 t+3 收盘价缺失/非有限/非正时，该股才记 pending。
        exact_t3_ms = row["exact_date_ms_t3"]
        if pd.isna(exact_t3_ms) or int(exact_t3_ms) != expected_t3_ms:
            pending_t3_codes.append(code)
            continue

        exact_close_t3 = row["exact_close_t3"]
        if pd.isna(exact_close_t3):
            pending_t3_codes.append(code)
            continue
        close_t3 = float(exact_close_t3)
        if not math.isfinite(close_t3) or close_t3 <= 0.0:
            pending_t3_codes.append(code)
            continue

        actual_t1 = row["date_ms_t1"]
        if pd.isna(actual_t1) or int(actual_t1) != expected_t1_ms:
            # t+1 未对齐市场交易日历：该股不可成交，open_t1 视为不存在。
            continue

        aligned_t1_codes.add(code)
        raw_open_t1 = row["open_t1"]
        if pd.isna(raw_open_t1):
            continue
        if not math.isfinite(float(raw_open_t1)) or float(raw_open_t1) <= 0.0:
            raise P4Error(
                f"信号 {date_text}/{code}/{signal['unit']} 的 t+1 开盘价非法"
            )
        open_available_codes.add(code)

    if pending_t3_codes:
        # 任一信号股缺 t+3 即整日延期；pending，不落盘且不进入评分分母。
        print(
            f"P4_SCORE SKIP date={date_text} "
            f"reason=missing_or_misaligned_t_plus_3_close "
            f"pending=true no_denominator=true "
            f"codes={sorted(set(pending_t3_codes))}"
        )
        return None

    # XS 中位数 universe 与训练 labelXS 使用同一过滤口径：
    # 信号日有 bar、预期 t+1 有开盘价、预期 t+3 有收盘价、
    # bars>MIN_BARS、amt20>=3e7（截至信号日的 20 bar 成交额均值，含信号
    # 日当根），并进一步要求调整后 gap<0.098，即可成交。
    # bars 为含信号日的累计 bar 计数（信号日当天也计入），训练口径 bars 为
    # 0-based（信号日 bars=n-1），故 bars>250 等价于 COUNT(*)-1>=250，
    # 即总 bar 数 n>=251，与训练 bars>=250 完全一致。
    universe = lead[
        lead["exact_open_t1"].notna()
        & lead["exact_close_t3"].notna()
        & (lead["bars"] > MIN_BARS)
        & (lead["amt20"] >= MIN_AMT20)
    ].copy()
    if universe.empty:
        raise P4Error(
            f"信号日 {date_text} 没有满足训练 labelXS 过滤口径的 XS 股票"
        )

    open_values = universe["exact_open_t1"].to_numpy(dtype=float)
    close_values = universe["exact_close_t3"].to_numpy(dtype=float)
    if not np.isfinite(open_values).all():
        raise P4Error(f"信号日 {date_text} 的 XS universe t+1 开盘价存在非法值")
    if not np.isfinite(close_values).all():
        raise P4Error(f"信号日 {date_text} 的 XS universe t+3 收盘价存在非法值")
    if not np.all(open_values > 0.0):
        raise P4Error(f"信号日 {date_text} 的 XS universe t+1 开盘价存在非正值")
    if not np.all(close_values > 0.0):
        raise P4Error(f"信号日 {date_text} 的 XS universe t+3 收盘价存在非正值")

    needed_codes = set(universe["thscode"].astype(str))
    needed_codes.update(signal["thscode"] for signal in signals)

    window_start_ms = previous_window_start(conn, signal_date)
    frame = fetch_adjustment_window(conn, window_start_ms, expected_t3_ms)
    if frame.empty:
        raise P4Error(f"信号日 {date_text} 的调整窗口为空")

    frame["thscode"] = frame["thscode"].astype(str)
    frame = frame[frame["thscode"].isin(needed_codes)].copy()
    if frame.empty:
        raise P4Error(f"信号日 {date_text} 的调整窗口缺少所需股票")
    frame["date"] = [
        ms_to_shanghai_date(value) for value in frame["date_ms"].to_numpy()
    ]
    frame = frame.sort_values(["thscode", "date_ms"]).reset_index(drop=True)

    if frame.duplicated(["thscode", "date_ms"]).any():
        raise P4Error(f"信号日 {date_text} 的 daily_k 存在重复 date_ms")
    if frame.duplicated(["thscode", "date"]).any():
        raise P4Error(f"信号日 {date_text} 的 daily_k 存在重复日线")

    events = fetch_adjustment_events(conn, frame, needed_codes)
    ac, ao = compute_adjusted_prices(frame, events)

    position: dict[tuple[str, int], int] = {}
    for index, row in frame.iterrows():
        position[(str(row["thscode"]), int(row["date_ms"]))] = index

    universe_returns: list[float] = []
    for row in universe.itertuples(index=False):
        code = str(row.thscode)
        key_t = (code, int(row.date_ms))
        key_t1 = (code, int(row.exact_date_ms_t1))
        key_t3 = (code, int(row.exact_date_ms_t3))
        if any(key not in position for key in (key_t, key_t1, key_t3)):
            raise P4Error(
                f"信号日 {date_text} 的全市场股票 {code} 缺少信号日/t+1/t+3 行"
            )

        ac_t = float(ac[position[key_t]])
        ao_t1 = float(ao[position[key_t1]])
        ac_t3 = float(ac[position[key_t3]])
        if (
            not math.isfinite(ac_t)
            or not math.isfinite(ao_t1)
            or not math.isfinite(ac_t3)
            or ac_t <= 0.0
            or ao_t1 <= 0.0
            or ac_t3 <= 0.0
        ):
            raise P4Error(
                f"信号日 {date_text} 的全市场股票 {code} 调整价格非法"
            )

        gap = ao_t1 / ac_t - 1.0
        if not math.isfinite(gap):
            raise P4Error(
                f"信号日 {date_text} 的全市场股票 {code} 调整后跳空幅度非法"
            )
        if gap >= UNTRADABLE_GAP:
            continue

        universe_return = ac_t3 / ao_t1 - 1.0 - EXEC_COST
        if not math.isfinite(universe_return):
            raise P4Error(f"信号日 {date_text} 的 XS 截面收益非法")
        universe_returns.append(universe_return)

    if not universe_returns:
        raise P4Error(
            f"信号日 {date_text} 没有调整后可成交的 XS universe 股票"
        )
    xs_median = float(np.median(np.asarray(universe_returns, dtype=float)))

    outputs: list[dict[str, Any]] = []
    internal_returns: dict[tuple[str, str], float | None] = {}

    for signal in signals:
        code = signal["thscode"]
        row = lead_by_code.loc[code]
        key_t = (code, int(row["date_ms"]))
        key_t3 = (code, expected_t3_ms)

        if any(key not in position for key in (key_t, key_t3)):
            raise P4Error(
                f"信号 {date_text}/{code}/{signal['unit']} 缺少调整窗口行"
            )

        ac_t = float(ac[position[key_t]])
        ac_t3 = float(ac[position[key_t3]])
        if (
            not math.isfinite(ac_t)
            or not math.isfinite(ac_t3)
            or ac_t <= 0.0
            or ac_t3 <= 0.0
        ):
            raise P4Error(
                f"信号 {date_text}/{code}/{signal['unit']} 的调整收盘价非法"
            )

        if code in open_available_codes:
            key_t1 = (code, expected_t1_ms)
            if key_t1 not in position:
                raise P4Error(
                    f"信号 {date_text}/{code}/{signal['unit']} 缺少调整窗口 t+1 行"
                )
            ao_t1 = float(ao[position[key_t1]])
            if not math.isfinite(ao_t1) or ao_t1 <= 0.0:
                raise P4Error(
                    f"信号 {date_text}/{code}/{signal['unit']} 的调整开盘价非法"
                )

            # 冻结 ret_exec：调整后 open(t+1) -> close(t+3)，扣除 EXEC_COST。
            internal_ret_exec = ac_t3 / ao_t1 - 1.0 - EXEC_COST
            if not math.isfinite(internal_ret_exec):
                raise P4Error(
                    f"信号 {date_text}/{code}/{signal['unit']} 的 ret_exec 非法"
                )

            # 使用调整价格，避免除权日未调整跳空误触发阈值。
            gap = ao_t1 / ac_t - 1.0
            if not math.isfinite(gap):
                raise P4Error(
                    f"信号 {date_text}/{code}/{signal['unit']} 的跳空幅度非法"
                )
            untradable = gap >= UNTRADABLE_GAP
        else:
            internal_ret_exec = None
            untradable = True

        # ret_close/win_close 仅保留为诊断输出，不属于 P4_prereg 口径，
        # 不得对外宣传为胜率。
        ret_close = ac_t3 / ac_t - 1.0 - EXEC_COST
        if not math.isfinite(ret_close):
            raise P4Error(
                f"信号 {date_text}/{code}/{signal['unit']} 的 ret_close 非法"
            )

        if untradable:
            ret_exec: float | None = None
            win_exec = 0
            win_xs = 0
        else:
            ret_exec = float(internal_ret_exec)
            win_exec = int(ret_exec > 0.0)
            win_xs = int(ret_exec > xs_median)

        outputs.append(
            {
                "date": date_text,
                "thscode": code,
                "p": float(signal["p"]),
                "unit": signal["unit"],
                "b20": float(signal["b20"]),
                "p_up": float(signal["p_up"]),
                "ret_exec": ret_exec,
                "ret_close": float(ret_close),
                "win_exec": win_exec,
                "win_close": int(ret_close > 0.0),
                "win_xs": win_xs,
                "untradable": bool(untradable),
            }
        )
        internal_returns[(date_text, code)] = None if untradable else internal_ret_exec

    return outputs, internal_returns, universe_returns


def load_label_overlap(
    conn: duckdb.DuckDBPyConnection,
    dates: list[date],
    needed_codes: set[str],
) -> tuple[
    dict[tuple[str, str], float | None],
    tuple[date | None, date | None],
    set[date],
]:
    probe = conn.execute(
        "SELECT * FROM read_parquet(?) LIMIT 0", [str(LABELS_PATH)]
    )
    columns = [item[0] for item in probe.description]
    missing = {"date", "retA3"}.difference(columns)
    if missing:
        raise P4Error(
            f"labels_h.parquet 缺少字段：{sorted(missing)}；实际字段={columns}"
        )

    coverage_raw = conn.execute(
        """
            SELECT MIN(CAST("date" AS DATE)), MAX(CAST("date" AS DATE))
            FROM read_parquet(?)
        """,
        [str(LABELS_PATH)],
    ).fetchone()
    coverage = (
        coverage_raw[0] if coverage_raw and coverage_raw[0] is not None else None,
        coverage_raw[1] if coverage_raw and coverage_raw[1] is not None else None,
    )

    if not dates:
        return {}, coverage, set()

    placeholders = ",".join("?" for _ in dates)

    # 日期级覆盖独立查询：仅判断日期上是否存在任一 labels_h 行，不按 code 过滤。
    overlap_rows = conn.execute(
        f"""
            SELECT DISTINCT CAST("date" AS DATE) AS label_date
            FROM read_parquet(?)
            WHERE CAST("date" AS DATE) IN ({placeholders})
        """,
        [str(LABELS_PATH), *dates],
    ).fetchall()
    overlap_dates: set[date] = {
        row[0] for row in overlap_rows if row[0] is not None
    }

    sql = f"""
        SELECT
            thscode,
            CAST("date" AS DATE) AS label_date,
            retA3
        FROM read_parquet(?)
        WHERE CAST("date" AS DATE) IN ({placeholders})
    """
    label_df = conn.execute(sql, [str(LABELS_PATH), *dates]).df()
    if label_df.empty:
        return {}, coverage, overlap_dates

    label_df["thscode"] = label_df["thscode"].astype(str)
    label_df = label_df[label_df["thscode"].isin(needed_codes)].copy()

    labels: dict[tuple[str, str], float | None] = {}
    for row in label_df.itertuples(index=False):
        label_date = row.label_date
        # DuckDB .df() 的 DATE 列返回 pandas Timestamp，其 isoformat() 带时间部分
        # （"2026-11-20T00:00:00"），与 internal_returns 的 date.isoformat() 键不一致；
        # 先归一化为 date（兼容 Timestamp / date），再取 isoformat。
        if hasattr(label_date, "date"):
            label_date = label_date.date()
        elif not isinstance(label_date, date):
            label_date = pd.Timestamp(label_date).date()
        key = (str(row.thscode), label_date.isoformat())
        if key in labels:
            raise P4Error(f"labels_h.parquet 存在重复键：{key}")
        if row.retA3 is None or pd.isna(row.retA3):
            labels[key] = None
        else:
            labels[key] = finite_float(
                row.retA3, f"labels_h.parquet {key} 的 retA3"
            )
    return labels, coverage, overlap_dates

def run_self_check(
    conn: duckdb.DuckDBPyConnection,
    outputs: list[dict[str, Any]],
    internal_returns: dict[tuple[str, str], float | None],
    universe_returns: list[float],
) -> None:
    scored_dates = sorted({output["date"] for output in outputs})
    parsed_dates = [date.fromisoformat(value) for value in scored_dates]
    needed_codes = {output["thscode"] for output in outputs}

    labels, coverage, overlap_dates = load_label_overlap(
        conn, parsed_dates, needed_codes
    )
    coverage_start, coverage_end = coverage
    coverage_text = (
        f"{coverage[0].isoformat()}..{coverage[1].isoformat()}"
        if coverage[0] is not None and coverage[1] is not None
        else "empty"
    )

    # labels_h 完全无行时不存在自检基准，禁止继续落盘评分。
    if outputs and coverage_start is None and coverage_end is None:
        raise P4Error(
            "labels_h 为空/无覆盖，不得评分：labels_h.parquet 完全无行"
        )

    if not scored_dates:
        print(
            "P4_SCORE SELF_CHECK SKIP reason=no_scored_dates "
            f"labels_h_coverage={coverage_text}"
        )
        return

    if coverage_start is None or coverage_end is None:
        for evaluated_date in parsed_dates:
            print(
                "P4_SCORE SELF_CHECK SKIP "
                f"reason=evaluated_date_outside_labels_h_coverage "
                f"labels_h_coverage={coverage_text} "
                f"evaluated_date={evaluated_date.isoformat()}"
            )
        return

    inside_dates = [
        evaluated_date
        for evaluated_date in parsed_dates
        if coverage_start <= evaluated_date <= coverage_end
    ]
    outside_dates = [
        evaluated_date
        for evaluated_date in parsed_dates
        if not coverage_start <= evaluated_date <= coverage_end
    ]

    for evaluated_date in outside_dates:
        print(
            "P4_SCORE SELF_CHECK SKIP "
            f"reason=evaluated_date_outside_labels_h_coverage "
            f"labels_h_coverage={coverage_text} "
            f"evaluated_date={evaluated_date.isoformat()}"
        )

    if not inside_dates:
        return

    missing_overlap = [
        evaluated_date
        for evaluated_date in inside_dates
        if evaluated_date not in overlap_dates
    ]
    if missing_overlap:
        raise P4Error(
            "被评信号日位于 labels_h 覆盖范围内但无标签重叠（数据问题）："
            f"coverage={coverage_text} "
            f"dates={[value.isoformat() for value in missing_overlap]}"
        )

    # 日期级重叠检查保留：labels_h 覆盖区间外的信号日按既有口径跳过，
    # 逐信号自检只针对落在覆盖区间内的信号日。
    inside_date_set = set(inside_dates)
    internal_returns = {
        key: value
        for key, value in internal_returns.items()
        if date.fromisoformat(key[0]) in inside_date_set
    }
    inside_outputs = [
        output
        for output in outputs
        if date.fromisoformat(output["date"]) in inside_date_set
    ]

    # internal_returns 的键为 (signal_date, thscode)，labels_h 的键为
    # (thscode, label_date)，统一到 (signal_date, thscode) 口径再比对。
    labels_by_date: dict[tuple[str, str], float | None] = {
        (label_date, code): value
        for (code, label_date), value in labels.items()
    }

    mismatches: list[str] = []
    missing_keys: list[tuple[str, str]] = []
    max_abs_diff = 0.0
    checked = 0
    skipped_untradable = 0

    for key, calculated in internal_returns.items():
        if calculated is None:
            # t+1 无 bar 的信号不可成交，不要求 labels_h 中存在对应 key。
            skipped_untradable += 1
            continue
        if key not in labels_by_date:
            missing_keys.append(key)
            continue
        expected = labels_by_date[key]
        if expected is None:
            mismatches.append(
                f"{key} calculated={calculated} labels_h.retA3={expected}"
            )
            continue
        difference = abs(calculated - expected)
        max_abs_diff = max(max_abs_diff, difference)
        checked += 1
        if difference >= SELF_CHECK_TOL:
            mismatches.append(
                f"{key} calculated={calculated:.12g} "
                f"labels_h.retA3={expected:.12g} abs_diff={difference:.12g}"
            )

    if missing_keys:
        raise P4Error(
            "自检缺少 labels_h 标签（逐信号覆盖不全）："
            f"missing={sorted(missing_keys)}"
        )

    if mismatches:
        detail = "\n".join(mismatches[:20])
        raise P4Error(
            "ret_exec 与 labels_h.retA3 自检 mismatch：\n" + detail
        )

    if checked + skipped_untradable != len(internal_returns):
        raise P4Error(
            "自检覆盖不足："
            f"checked={checked} "
            f"skipped_untradable={skipped_untradable} "
            f"expected={len(internal_returns)} "
            f"labels_h_coverage={coverage_text}"
        )

    if not universe_returns:
        raise P4Error(
            "自检覆盖不足："
            f"checked={checked} "
            f"skipped_untradable={skipped_untradable} "
            f"expected={len(internal_returns)} "
            f"universe_empty=true "
            f"labels_h_coverage={coverage_text}"
        )

    # 全部信号不可成交时仍保留输出并计入分母，仅跳过逐信号标签比对。
    all_signals_untradable = (
        checked == 0
        and skipped_untradable == len(internal_returns)
        and bool(inside_outputs)
        and all(bool(output["untradable"]) for output in inside_outputs)
        and bool(universe_returns)
    )
    if all_signals_untradable:
        print(
            "P4_SCORE SELF_CHECK SKIP reason=all_signals_untradable "
            f"rows={len(inside_outputs)} "
            f"skipped_untradable={skipped_untradable} "
            f"universe_rows={len(universe_returns)} "
            f"labels_h_coverage={coverage_text}"
        )
        return

    if checked <= 0:
        raise P4Error(
            "自检覆盖不足："
            f"checked={checked} "
            f"skipped_untradable={skipped_untradable} "
            f"expected={len(internal_returns)} "
            f"labels_h_coverage={coverage_text}"
        )

    print(
        "P4_SCORE SELF_CHECK PASS "
        f"rows={checked} skipped_untradable={skipped_untradable} "
        f"max_abs_diff={max_abs_diff:.12g} "
        f"labels_h_coverage={coverage_text}"
    )


def append_scores(outputs: list[dict[str, Any]], scores_path: Path) -> None:
    if not outputs:
        return

    needs_separator = False
    if scores_path.exists() and scores_path.stat().st_size > 0:
        with scores_path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            needs_separator = handle.read(1) != b"\n"

    with scores_path.open("ab") as handle:
        if needs_separator:
            handle.write(b"\n")
        for output in outputs:
            line = json.dumps(
                output,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            handle.write(line.encode("utf-8") + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def print_summaries(outputs: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for output in outputs:
        grouped[output["date"]].append(output)

    for signal_date in sorted(grouped):
        rows = grouped[signal_date]
        n = len(rows)
        win_exec_rate = sum(int(row["win_exec"]) for row in rows) / n
        # win_close_rate 仅为诊断汇总，不属于 P4_prereg 胜率口径。
        win_close_rate = sum(int(row["win_close"]) for row in rows) / n
        win_xs_rate = sum(int(row["win_xs"]) for row in rows) / n
        untradable_n = sum(int(bool(row["untradable"])) for row in rows)
        print(
            f"P4_SCORE SUMMARY date={signal_date} n={n} "
            f"win_exec_rate={win_exec_rate:.6f} "
            f"win_close_rate={win_close_rate:.6f} "
            f"win_xs_rate={win_xs_rate:.6f} "
            f"untradable_n={untradable_n} "
            f"pending_rule=any_signal_missing_t3_skips_entire_day_"
            f"pending_no_denominator"
        )


def check_required_files(
    signals_path: Path,
    scores_path: Path,
) -> None:
    for path in (
        signals_path,
        DAILY_PATH,
        ADJUSTMENT_PATH,
        LABELS_PATH,
    ):
        if not path.exists():
            raise P4Error(f"必需文件不存在：{path}")
        if not path.is_file():
            raise P4Error(f"必需路径不是普通文件：{path}")
    if scores_path.exists() and not scores_path.is_file():
        raise P4Error(f"{scores_path} 存在但不是普通文件")


def run(args: argparse.Namespace) -> int:
    allow_pre_floor = bool(getattr(args, "allow_pre_floor", False))
    if (
        not allow_pre_floor
        and args.date is not None
        and args.date < HARD_MIN_SIGNAL_DATE
    ):
        raise P4Error(
            f"--date={args.date.isoformat()} 早于硬下限 "
            f"{HARD_MIN_SIGNAL_DATE.isoformat()}（P4_prereg.md §5）",
            2,
        )

    signals_path = Path(args.signals)
    scores_path = Path(args.scores)

    check_required_files(signals_path, scores_path)
    enforce_memory_floor(args.mem_floor_mb, args.allow_low_mem)

    raw_signals = read_jsonl(signals_path)
    signals = validate_signals(
        raw_signals,
        signals_path,
        allow_pre_floor=allow_pre_floor,
    )
    existing_keys = load_existing_score_keys(scores_path)

    selected = [
        signal
        for signal in signals
        if args.date is None or signal["date"] == args.date.isoformat()
    ]
    if not selected:
        print("P4_SCORE NOTHING_DUE")
        return 0

    pending = [
        signal
        for signal in selected
        if (signal["date"], signal["thscode"], signal["unit"])
        not in existing_keys
    ]
    if not pending:
        print("P4_SCORE NOTHING_DUE")
        return 0

    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for signal in pending:
        by_date[signal["date"]].append(signal)

    outputs: list[dict[str, Any]] = []
    internal_returns: dict[tuple[str, str], float | None] = {}
    universe_returns: list[float] = []

    conn = duckdb.connect(database=":memory:")
    try:
        for date_text in sorted(by_date):
            result = score_signal_day(
                conn,
                date.fromisoformat(date_text),
                by_date[date_text],
            )
            if result is None:
                continue
            day_outputs, day_internal, day_universe_returns = result
            outputs.extend(day_outputs)
            internal_returns.update(day_internal)
            universe_returns.extend(day_universe_returns)

        run_self_check(conn, outputs, internal_returns, universe_returns)
    finally:
        conn.close()

    if not outputs:
        print("P4_SCORE NOTHING_DUE")
        return 0

    new_keys = [
        (output["date"], output["thscode"], output["unit"])
        for output in outputs
    ]
    if len(new_keys) != len(set(new_keys)):
        raise P4Error("本次待写评分中存在重复 date+thscode+unit")
    overlap = existing_keys.intersection(new_keys)
    if overlap:
        raise P4Error(f"待写评分与已有评分键重复：{sorted(overlap)}")

    append_scores(outputs, scores_path)
    print_summaries(outputs)
    return 0


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except P4Error as exc:
        print(f"P4_SCORE ERROR: {exc}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:
        print(
            f"P4_SCORE ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
