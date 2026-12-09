#!/usr/bin/env python3
"""Resume for build_dataset5.py: DuckDB phase only.

Parts phase already finished (data/parts3 has 5396 parts, ~2.8GB). The full
build died with SIGKILL (no traceback) right after "parts done", while the
DuckDB COPY was running -- almost certainly OOM: dataset_v3.parquet was left
0 bytes and by_year3 was never created.

This script re-runs ONLY the COPY + partition + row-count steps, reusing the
parts on disk, with a smaller DuckDB footprint (threads=2, memory_limit 3GB)
to lower OOM risk. It does NOT touch the parts phase (no rmtree).

Usage: .venv/bin/python -u build_dataset5_resume.py > build5_resume.log 2>&1
Acceptance: "BUILD5 DONE" in log, dataset_v3.parquet rows ~= 7.38M,
data/by_year3 partitions present for 2016..2026.
"""
import duckdb, glob, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "data/parts3")
OUT = os.path.join(HERE, "data/dataset_v3.parquet")
t0 = time.time()

parts = sorted(glob.glob(os.path.join(PARTS, "p*.parquet")))
print(f"parts on disk: {len(parts)}", flush=True)
assert len(parts) >= 5000, "parts incomplete, rerun full build_dataset5.py instead"

if os.path.exists(OUT) and os.path.getsize(OUT) == 0:
    os.remove(OUT)
    print("removed stale 0-byte dataset_v3.parquet", flush=True)

con = duckdb.connect()
con.execute("PRAGMA memory_limit='3GB'")
con.execute("PRAGMA threads=2")

FEATS = ["ret1", "ret3", "ret5", "ret10", "ret20", "ret60", "ma5_ratio", "ma20_ratio", "ma60_ratio",
         "vol10", "vol20", "vol60", "atr14", "volr5", "volr20", "rsi14", "macd_hist", "pos250", "dd60",
         "skew20", "limitup20", "gap1", "rs20", "rs60",
         "on10", "intra10", "shadow20", "vp_corr20", "share_chg", "downvol20", "voljump", "spike",
         "amihud20", "clv20", "streak",
         "de20", "vss20", "sva20", "acf20", "aer", "dpp20", "edc20", "cp20", "hvret20", "skewv20",
         "hhi20", "vqs20", "vac20", "rvrd20", "rverd20"]
rank_sql = ", ".join(
    f"(rank() OVER (PARTITION BY date ORDER BY {c}) - 1) / nullif(count(*) OVER (PARTITION BY date) - 1, 0) AS {c}_r"
    for c in FEATS)
feat_sql = ", ".join(FEATS)
sql = f"""
COPY (
  SELECT thscode, date, labelA, labelB, retA, {feat_sql}, {rank_sql}
  FROM read_parquet('{PARTS}/*.parquet')
  WHERE bars >= 250 AND amt20 >= 3e7 AND tradable AND labelA IS NOT NULL AND labelB IS NOT NULL
) TO 'data/dataset_v3.parquet' (FORMAT PARQUET)
"""
con.execute(sql)
print("COPY done", f"{time.time()-t0:.0f}s", flush=True)
con.execute("""
COPY (SELECT *, year(date) AS y FROM read_parquet('data/dataset_v3.parquet'))
TO 'data/by_year3' (FORMAT PARQUET, PARTITION_BY (y), OVERWRITE_OR_IGNORE)
""")
r = con.execute("SELECT count(*) FROM read_parquet('data/dataset_v3.parquet')").fetchone()
print("dataset_v3 rows:", r[0], flush=True)
print("BUILD5 DONE", f"{time.time()-t0:.0f}s")
