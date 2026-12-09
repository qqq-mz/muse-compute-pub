#!/bin/bash
### jobs/p4_daily_local.sh
# jobs/p4_daily_local.sh —— P4 前瞻纸面跟踪每日流水线「步 B」本机端（收盘后由推进员执行）
#
# 流程：fetch_dumps2.py 重下 daily_k_full.parquet / adjustment_factors.parquet
#       → 校验 daily_k 最大日期必须等于今天（否则 DAILY_FETCH_STALE / exit 2；
#         仅 FORCE_HOLIDAY=1 显式确认今天非交易日且 MAXD==PREV_TRADE 时 exit 0）
#       → gh release upload sp-data-v3 --clobber data/daily_k_full.parquet
#       → gh workflow run worker.yml -f job=p4_daily.sh（工人端跑 p4_daily.sh）
# ROOT 由脚本所在目录推导（jobs/ 的上一级），不写死绝对路径。
set -u
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || { echo "CHDIR FAIL"; exit 1; }
mkdir -p results dl

REPO="qqq-mz/muse-compute"
TODAY="$(TZ=Asia/Shanghai date +%F)" || { echo "DATE FAIL"; exit 1; }

command -v gh >/dev/null 2>&1 || { echo "缺少 gh（GitHub CLI）"; exit 1; }
[ -x .venv/bin/python ] || { echo "缺少 .venv/bin/python"; exit 1; }

{
  echo "utc: $(date -u +%FT%TZ)"
  echo "cpus: $(nproc)"
  free -m
  df -h . | tail -1
  if [ -x .venv/bin/python ]; then .venv/bin/python --version; else python3 --version; fi
  echo "root: $ROOT"
  echo "today: $TODAY"
} | tee results/p4_local_specs.txt

echo "=== fetch dumps (daily_k_full.parquet, adjustment_factors.parquet) ==="
.venv/bin/python -u fetch_dumps2.py 2>&1 | tee results/fetch_dumps2.log
FETCH_RC=${PIPESTATUS[0]}
if [ "$FETCH_RC" -ne 0 ]; then echo "FETCH FAIL (exit $FETCH_RC)"; exit 1; fi

for f in data/daily_k_full.parquet data/adjustment_factors.parquet; do
  [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done

echo "=== check daily_k freshness ==="
FRESHNESS="$(
.venv/bin/python - "$TODAY" <<'PY'
import sys
import duckdb
import pandas as pd

today = sys.argv[1]
path = "data/daily_k_full.parquet"
con = duckdb.connect()
cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()]

if "date_ms" in cols:
    mx_ms = con.execute(f"SELECT max(date_ms) FROM read_parquet('{path}')").fetchone()[0]
    if mx_ms is None:
        raise SystemExit("daily_k_full.parquet 为空")

    ts = pd.Timestamp(today, tz="Asia/Shanghai")
    lo = int(ts.timestamp() * 1000)
    hi = int((ts + pd.Timedelta(days=1)).timestamp() * 1000)

    today_count = con.execute(
        f"SELECT count(*) FROM read_parquet('{path}') WHERE date_ms >= {lo} AND date_ms < {hi}"
    ).fetchone()[0]
    prev_ms = con.execute(
        f"SELECT max(date_ms) FROM read_parquet('{path}') WHERE date_ms < {lo}"
    ).fetchone()[0]

    def as_date(ms):
        return pd.to_datetime([ms], unit="ms", utc=True).tz_convert("Asia/Shanghai")[0].date()

    max_date = as_date(mx_ms)
    prev_date = as_date(prev_ms) if prev_ms is not None else None
elif "date" in cols:
    max_date = con.execute(
        f"SELECT max(CAST(date AS DATE)) FROM read_parquet('{path}')"
    ).fetchone()[0]
    if max_date is None:
        raise SystemExit("daily_k_full.parquet 为空")

    today_count = con.execute(
        f"SELECT count(*) FROM read_parquet('{path}') WHERE CAST(date AS DATE) = DATE '{today}'"
    ).fetchone()[0]
    prev_date = con.execute(
        f"SELECT max(CAST(date AS DATE)) FROM read_parquet('{path}') "
        f"WHERE CAST(date AS DATE) < DATE '{today}'"
    ).fetchone()[0]
else:
    raise SystemExit("daily_k_full.parquet 既无 date_ms 也无 date 列")

print(
    f"{max_date.isoformat()}\t"
    f"{1 if today_count else 0}\t"
    f"{prev_date.isoformat() if prev_date is not None else '-'}"
)
PY
)" || { echo "DAILY_FETCH_CHECK FAIL"; exit 1; }

IFS=$'\t' read -r MAXD TODAY_IN PREV_TRADE <<< "$FRESHNESS"
case "$TODAY_IN" in
  0|1) ;;
  *) echo "DAILY_FETCH_CHECK FAIL: 非法交易日判定"; exit 1 ;;
esac

echo "daily_k max date: $MAXD ; today: $TODAY"
if [ "$TODAY_IN" = "1" ]; then
  if [ "$MAXD" != "$TODAY" ]; then
    echo "DAILY_FETCH_STALE: daily_k 最大日期 $MAXD != 今天 $TODAY，拒绝派发工人跑旧数据"
    exit 2
  fi
else
  if [[ "$MAXD" < "$TODAY" ]]; then
    if [ "${FORCE_HOLIDAY:-0}" = "1" ]; then
      if [ "$MAXD" != "$PREV_TRADE" ]; then
        echo "DAILY_FETCH_STALE: daily_k 最大日期 $MAXD != 上一交易日 $PREV_TRADE，显式 holiday 覆盖拒绝放行"
        exit 2
      fi
      echo "NON_TRADING_DAY: 今天 $TODAY 不在 daily_k 交易日集合内，最新交易日为 $MAXD，不派发"
      exit 0
    fi
    echo "DAILY_FETCH_STALE: 今天 $TODAY 不在 daily_k 交易日集合内，daily_k 最大日期为 $MAXD，拒绝派发工人跑旧数据"
    exit 2
  fi
  echo "DAILY_FETCH_CHECK_INVALID: 今天不在交易日集合内，且 daily_k 最大日期 $MAXD 不是今天之前的最近交易日 $PREV_TRADE"
  exit 1
fi

echo "=== integrity check before upload ==="
command -v sha256sum >/dev/null 2>&1 || { echo "缺少 sha256sum"; exit 1; }
for f in data/daily_k_full.parquet data/adjustment_factors.parquet; do
  if [ ! -f "$f" ] || [ ! -s "$f" ]; then
    echo "INTEGRITY FAIL: $f 不存在、为空或大小为 0"
    exit 1
  fi

  SIZE="$(wc -c < "$f")" || { echo "SIZE CHECK FAIL: $f"; exit 1; }
  SIZE="${SIZE//[[:space:]]/}"
  if [ "$SIZE" -le 0 ]; then
    echo "INTEGRITY FAIL: $f 大小为 0"
    exit 1
  fi

  SHA256="$(sha256sum "$f")" || { echo "SHA256 CHECK FAIL: $f"; exit 1; }
  SHA256="${SHA256%% *}"
  printf '%s size=%s bytes sha256=%s\n' "$f" "$SIZE" "$SHA256"
done

echo "=== upload daily_k_full.parquet and adjustment_factors.parquet to sp-data-v3 ==="
gh release upload sp-data-v3 --repo "$REPO" --clobber \
  data/daily_k_full.parquet data/adjustment_factors.parquet \
  || { echo "UPLOAD FAIL"; exit 1; }

echo "=== dispatch worker job (job=p4_daily.sh) ==="
gh workflow run worker.yml --repo "$REPO" -f job=p4_daily.sh || { echo "DISPATCH FAIL"; exit 1; }

echo "P4_DAILY_LOCAL DONE $(TZ=Asia/Shanghai date +%F)"
