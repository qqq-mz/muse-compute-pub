#!/bin/bash
# P4 emit check for the FROZEN model v1.2 (P4b acceptance gate, P4_prereg.md §9):
# does v1.2 actually emit p>=0.6 on real in-frame days? Scores the last 30
# in-frame trading days, then a 120d diagnostic for comparability with v1.1's
# 120d numbers (pooled 0.012%). PLUMBING ONLY -- counts say nothing about win
# rate; v1.2 scored days are OUTSIDE the cal window (2025H2), so emission is
# an honest OOS read. 30d gate verdict decides the freeze; 120d is
# diagnostic only (never gates).
# Flow mirrors p4_train.sh: download parts3 -> build dataset v3 -> validate
# -> download frozen model from release sp-p4-model -> run p4_emit_check.py.
# Verdict P4_EMIT_OK gates the v1.2 freeze and step B (p4_build_day.py).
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

cp sp_src/p4_emit_check.py sp_src/build_dataset5_resume.py sp_src/validate_v3.py "$SP/"

echo "=== download data from release sp-data-v3 ==="
cd dl
gh release download sp-data-v3 --repo qqq-mz/muse-compute || { echo "DOWNLOAD FAIL"; exit 1; }
ls -la
cat parts3.tar.gz.* | tar -xzf - -C "$SP/data" || { echo "EXTRACT parts FAIL"; exit 1; }
tar -xzf aux.tar.gz -C "$SP/data" || { echo "EXTRACT aux FAIL"; exit 1; }
cd "$ROOT"
rm -rf dl
echo "parts count: $(ls "$SP/data/parts3" | wc -l)"
df -h . | tail -1

echo "=== pip install (pinned to local .venv versions, fallback unpinned) ==="
pip install -q "duckdb==2.0.1" "pandas==3.1.2" "pyarrow==26.0.1" "numpy==2.5.5" \
  "lightgbm==4.7.0" "scikit-learn==1.9.1" \
  || pip install -q duckdb pandas pyarrow numpy lightgbm scikit-learn
python3 -c "import duckdb, pandas, pyarrow, numpy, lightgbm, sklearn; print('deps ok')" \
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

echo "=== download frozen model v1.2 from release sp-p4-model ==="
gh release download sp-p4-model --repo qqq-mz/muse-compute \
  --pattern "p4_model_v1.2.pkl" --dir "$SP" || { echo "MODEL DOWNLOAD FAIL"; exit 1; }
gh release download sp-p4-model --repo qqq-mz/muse-compute \
  --pattern "p4_model_manifest_v1.2.json" --dir "$SP" || { echo "MANIFEST DOWNLOAD FAIL"; exit 1; }
ls -la p4_model_v1.2.pkl p4_model_manifest_v1.2.json

echo "=== P4 emit check: last 30 in-frame days ==="
python3 -u p4_emit_check.py --model p4_model_v1.2.pkl --manifest p4_model_manifest_v1.2.json 2>&1 | tee "$ROOT/results/p4_emit.log"
cp -f p4_emit_check.json "$ROOT/results/" 2>/dev/null || true
if grep -q "P4_EMIT_OK" "$ROOT/results/p4_emit.log"; then
  echo "P4_EMIT_OK" | tee "$ROOT/results/p4_emit_status.txt"
else
  echo "P4_EMIT_FAIL" | tee "$ROOT/results/p4_emit_status.txt"
  exit 1
fi

echo "=== P4 emit diagnostic: last 120 in-frame days (non-gating) ==="
python3 -u p4_emit_check.py --model p4_model_v1.2.pkl --manifest p4_model_manifest_v1.2.json \
  --days 120 --out p4_emit_check_120d_v12.json 2>&1 | tee "$ROOT/results/p4_emit_120d.log" || true
cp -f p4_emit_check_120d_v12.json "$ROOT/results/" 2>/dev/null || true
echo "=== ALL DONE ==="
