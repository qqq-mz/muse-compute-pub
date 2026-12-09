#!/usr/bin/env python3
"""Validate dataset_v3 built by build_dataset5_resume.py on the runner.

Writes results/v3_summary.json (path from argv[1], default results dir is
cwd-relative 'results') and exits nonzero on hard failures:
  - dataset_v3.parquet missing/empty
  - row count outside [7.0M, 7.8M] (expected ~= 7.38M per resume script)
  - rank feature columns (_r) != 50
  - by_year3 partitions missing any of 2022..2026 (needed by E11)
"""
import json, os, sys, glob

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.getcwd(), "results", "v3_summary.json")

import pyarrow.parquet as pq

summary = {"ok": False, "errors": []}
v3 = os.path.join(HERE, "data", "dataset_v3.parquet")
if not os.path.exists(v3) or os.path.getsize(v3) == 0:
    summary["errors"].append("dataset_v3.parquet missing or 0 bytes")
else:
    pf = pq.ParquetFile(v3)
    names = pf.schema.names
    summary["v3_bytes"] = os.path.getsize(v3)
    summary["v3_rows"] = pf.metadata.num_rows
    summary["n_cols"] = len(names)
    summary["n_rank_cols"] = len([c for c in names if c.endswith("_r")])
    summary["cols"] = names
    if not (7_000_000 <= pf.metadata.num_rows <= 7_800_000):
        summary["errors"].append(f"row count {pf.metadata.num_rows} outside [7.0M, 7.8M]")
    if summary["n_rank_cols"] != 50:
        summary["errors"].append(f"rank cols {summary['n_rank_cols']} != 50")

by3 = os.path.join(HERE, "data", "by_year3")
parts = {}
if os.path.isdir(by3):
    for d in sorted(glob.glob(os.path.join(by3, "y=*"))):
        y = os.path.basename(d).split("=")[1]
        files = glob.glob(os.path.join(d, "*.parquet"))
        rows = 0
        for f in files:
            rows += pq.ParquetFile(f).metadata.num_rows
        parts[y] = {"files": len(files), "rows": rows}
summary["by_year3"] = parts
for y in ("2022", "2023", "2024", "2025", "2026"):
    if y not in parts:
        summary["errors"].append(f"by_year3 missing partition y={y}")

summary["ok"] = not summary["errors"]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "cols"}, indent=1))
print("VALIDATE_V3", "PASS" if summary["ok"] else "FAIL")
sys.exit(0 if summary["ok"] else 1)
