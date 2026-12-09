#!/bin/bash
# CPCV + permutation correction on E11 predictions (protocol v2, frozen).
set -u
export PYTHONUNBUFFERED=1
ROOT="$PWD"
SP="$ROOT/sp"
mkdir -p "$SP/data" results dl
free -m | tee results/specs.txt
cp sp_src/cpcv_correct.py "$SP/"
cd dl
gh release download sp-data-v3 --repo qqq-mz/muse-compute || { echo "DOWNLOAD FAIL"; exit 1; }
tar -xzf aux.tar.gz -C "$SP/data" || { echo "EXTRACT aux FAIL"; exit 1; }
tar -xzf cpcv_data.tar.gz -C "$SP" || { echo "EXTRACT cpcv FAIL"; exit 1; }
cd "$ROOT"; rm -rf dl
ls "$SP"; ls "$SP/data"
pip install -q "pandas==3.1.2" "pyarrow==26.0.1" "numpy==2.5.5" || pip install -q pandas pyarrow numpy
cd "$SP"
python3 -u cpcv_correct.py --pred-prefix E11 --skip-ensemble --report "$ROOT/results/cpcv_e11_results.md" 2>&1 | tee "$ROOT/results/cpcv.log"
grep -q "VERDICT CPCV" "$ROOT/results/cpcv.log" && echo CPCV_OK > "$ROOT/results/cpcv_status.txt" || echo CPCV_INCOMPLETE > "$ROOT/results/cpcv_status.txt"
echo "=== CPCV JOB DONE ==="
