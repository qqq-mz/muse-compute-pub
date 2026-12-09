#!/bin/bash
# E11 pipeline on Actions runner: fetch parts3 -> build dataset v3 (resume
# script, unchanged logic) -> validate v3 -> leak-gate + E11 training (H=3).
# Results land in results/ (uploaded as artifact by worker.yml).
set -u
export PYTHONUNBUFFERED=1
ROOT="$PWD"
SP="$ROOT/sp"
mkdir -p "$SP/data" "$SP/registry" results dl

{
  echo "utc: $(date -u +%FT%TZ)"
  echo "cpus: $(nproc)"
  free -m
  df -h . | tail -1
  python3 --version
} | tee results/specs.txt

cp sp_src/train_wf11.py sp_src/leak_guard.py sp_src/build_dataset5_resume.py sp_src/validate_v3.py "$SP/"
cp sp_src/registry/registry.py "$SP/registry/"

echo "=== download data from release sp-data-v3 ==="
cd dl
gh release download sp-data-v3 --repo qqq-mz/muse-compute || { echo "DOWNLOAD FAIL"; exit 1; }
ls -la
cat parts3.tar.gz.* | tar -xzf - -C "$SP/data" || { echo "EXTRACT parts FAIL"; exit 1; }
tar -xzf aux.tar.gz -C "$SP/data" || { echo "EXTRACT aux FAIL"; exit 1; }
cd "$ROOT"
rm -rf dl
echo "parts count: $(ls "$SP/data/parts3" | wc -l)"
ls -la "$SP/data"
df -h . | tail -1

echo "=== pip install (pinned to local .venv versions, fallback unpinned) ==="
pip install -q "duckdb==2.0.1" "pandas==3.1.2" "pyarrow==26.0.1" "numpy==2.5.5" \
  "lightgbm==4.7.0" "scikit-learn==1.9.1" \
  || pip install -q duckdb pandas pyarrow numpy lightgbm scikit-learn
python3 -c "import duckdb, pandas, pyarrow, numpy, lightgbm, sklearn; print('deps ok', duckdb.__version__, pandas.__version__, pyarrow.__version__, numpy.__version__, lightgbm.__version__, sklearn.__version__)" \
  | tee results/deps.txt

echo "=== build dataset v3 (resume script, logic unchanged) ==="
cd "$SP"
python3 -u build_dataset5_resume.py 2>&1 | tee "$ROOT/results/build.log"
if ! grep -q "BUILD5 DONE" "$ROOT/results/build.log"; then
  echo "BUILD FAIL"
  exit 1
fi

echo "=== validate v3 ==="
python3 validate_v3.py "$ROOT/results/v3_summary.json" 2>&1 | tee "$ROOT/results/validate.log"
if ! grep -q "VALIDATE_V3 PASS" "$ROOT/results/validate.log"; then
  echo "VALIDATE FAIL"
  exit 1
fi
df -h . | tail -1

echo "=== E11 training H=3 (leak_guard gate runs inside driver) ==="
python3 -u train_wf11.py 3 2>&1 | tee "$ROOT/results/e11.log"
cp -f wf_e11_folds.jsonl "$ROOT/results/" 2>/dev/null || true
cp -f predE11_*.parquet "$ROOT/results/" 2>/dev/null || true
cp -f registry/experiments.jsonl "$ROOT/results/registry_experiments.jsonl" 2>/dev/null || true
if grep -q "E11 H3 DRIVER DONE" "$ROOT/results/e11.log"; then
  echo "E11_OK" | tee "$ROOT/results/e11_status.txt"
else
  echo "E11_INCOMPLETE" | tee "$ROOT/results/e11_status.txt"
  exit 1
fi
echo "=== ALL DONE ==="
