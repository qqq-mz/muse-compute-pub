#!/bin/bash
# P4 frozen final model (v1.2, P4b re-open) on Actions runner: fetch parts3 -> build dataset v3
# (resume script) -> validate -> train p4_train_final.py -> dry-run 2026-11-20.
# Model artifact + manifest land in results/ and are uploaded to release
# sp-p4-model (frozen; daily jobs fetch it from there).
# Fallback/repro path: the local machine normally trains it (dataset already
# on disk there); use this job only if the local build/train fails.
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

cp sp_src/p4_train_final.py sp_src/build_dataset5_resume.py sp_src/validate_v3.py "$SP/"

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

echo "=== P4 frozen final model v1.2 (P4b re-open) ==="
python3 -u p4_train_final.py 2>&1 | tee "$ROOT/results/p4_train.log"
cp -f p4_model_v1.2.pkl p4_model_manifest_v1.2.json p4_dryrun_*.json \
  predP4_dryrun_*.parquet "$ROOT/results/" 2>/dev/null || true
if grep -q "P4_TRAIN DONE" "$ROOT/results/p4_train.log"; then
  echo "P4_TRAIN_OK" | tee "$ROOT/results/p4_status.txt"
else
  echo "P4_TRAIN_INCOMPLETE" | tee "$ROOT/results/p4_status.txt"
  exit 1
fi

echo "=== publish frozen model to release sp-p4-model ==="
gh release view sp-p4-model --repo qqq-mz/muse-compute >/dev/null 2>&1 \
  || gh release create sp-p4-model --repo qqq-mz/muse-compute \
     --title "P4 frozen model v1.2" \
     --notes "Frozen final model v1.2 for P4 forward paper tracking (P4b re-open, P4_prereg.md §9). v1.1 superseded (cross-regime uniform cal diluted Isotonic top steps: 120d pooled p>=0.6 0.012%). Do not retrain during the tracking window."
gh release upload sp-p4-model --repo qqq-mz/muse-compute --clobber \
  "$ROOT/results/p4_model_v1.2.pkl" "$ROOT/results/p4_model_manifest_v1.2.json" \
  "$ROOT/results"/p4_dryrun_*.json || echo "RELEASE UPLOAD FAIL (non-fatal)"
echo "=== ALL DONE ==="
