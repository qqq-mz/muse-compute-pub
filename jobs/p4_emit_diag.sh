#!/bin/bash
# P4 emit DIAGNOSTIC (not the §8 gate): score the last 120 in-frame days
# (2026-06..2026-11-20) with frozen v1.1 to discriminate two hypotheses for
# the 30-day P4_EMIT_FAIL (run 47953254206: pooled rate 0.023%, 4 emit days,
# PRIMARY 0 days):
#   (a) regime effect -- mid-2026 days emit at E11-like rates (~0.7-1%),
#       only the Oct-Nov weak window is dry; then the gate window, not the
#       model, was unrepresentative;
#   (b) structural -- emission ~0.02% across all of 2026; then the v1.1
#       cross-regime Isotonic top step is effectively unreachable and a
#       v1.2 calibration redesign is needed.
# Same plumbing as p4_emit.sh (parts3 -> build -> validate -> frozen model),
# but exits 0 once scoring completes: the numbers are the payload, the
# verdict field inside the JSON is reported against the same gates for
# reference only. Output p4_emit_check_120d.json never overwrites the
# 30-day gate artifact. PLUMBING ONLY -- all scored days are inside the
# cal window; says nothing about win rate.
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

echo "=== download frozen model v1.1 from release sp-p4-model ==="
gh release download sp-p4-model --repo qqq-mz/muse-compute \
  --pattern "p4_model_v1.1.pkl" --dir "$SP" || { echo "MODEL DOWNLOAD FAIL"; exit 1; }
gh release download sp-p4-model --repo qqq-mz/muse-compute \
  --pattern "p4_model_manifest.json" --dir "$SP" || { echo "MANIFEST DOWNLOAD FAIL"; exit 1; }
ls -la p4_model_v1.1.pkl p4_model_manifest.json

echo "=== P4 emit diagnostic: last 120 in-frame days ==="
python3 -u p4_emit_check.py --days 120 --out p4_emit_check_120d.json 2>&1 | tee "$ROOT/results/p4_emit_diag.log"
cp -f p4_emit_check_120d.json "$ROOT/results/" 2>/dev/null || { echo "DIAG JSON MISSING"; exit 1; }
if grep -q "P4_EMIT_OK" "$ROOT/results/p4_emit_diag.log"; then
  echo "P4_EMIT_OK (120d)" | tee "$ROOT/results/p4_emit_diag_status.txt"
else
  echo "P4_EMIT_FAIL (120d)" | tee "$ROOT/results/p4_emit_diag_status.txt"
fi
echo "P4_EMIT_DIAG_DONE"
