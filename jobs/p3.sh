#!/bin/bash
# P3 pre-registered stacking analysis (frozen thresholds, single run).
set -u
export PYTHONUNBUFFERED=1
ROOT="$PWD"; SP="$ROOT/sp"
mkdir -p "$SP/data" results dl
free -m | tee results/specs.txt
cp sp_src/p3_analysis.py "$SP/"
cd dl
gh release download sp-data-v3 --repo qqq-mz/muse-compute || { echo "DOWNLOAD FAIL"; exit 1; }
tar -xzf aux.tar.gz -C "$SP/data" || { echo "EXTRACT aux FAIL"; exit 1; }
tar -xzf cpcv_data.tar.gz -C "$SP" || { echo "EXTRACT cpcv FAIL"; exit 1; }
tar -xzf p3_data.tar.gz -C "$SP" || { echo "EXTRACT p3 FAIL"; exit 1; }
cd "$ROOT"; rm -rf dl
pip install -q "pandas==3.1.2" "pyarrow==26.0.1" "numpy==2.5.5" || pip install -q pandas pyarrow numpy
cd "$SP"
python3 -u p3_analysis.py 2>&1 | tee "$ROOT/results/p3.log"
cp -f p3_results.json "$ROOT/results/" 2>/dev/null || true
grep -q "P3 DONE" "$ROOT/results/p3.log" && echo P3_OK > "$ROOT/results/p3_status.txt" || echo P3_INCOMPLETE > "$ROOT/results/p3_status.txt"
echo "=== P3 JOB DONE ==="
