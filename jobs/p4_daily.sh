#!/bin/bash
# jobs/p4_daily.sh —— P4 前瞻纸面跟踪每日流水线「步 B」工人端 job（workflow_dispatch 输入名 job=p4_daily.sh）
#
# 冻结约束（本脚本一律不改）：模型 p4_model_v1.2（Release sp-p4-model）；
#   信号阈值 p>=0.6 / p_up>=0.5 / mkt_breadth20>0.5（P4_prereg.md §2）；
#   不可成交线 0.098、成本 0.0015（P4_prereg.md §3）；
#   信号日硬下限 2026-12-07（P4_prereg.md §5，日期早于该下限一律拒绝执行 exit 2，不落盘任何信号）。
# 流程：下载数据/模型/前向状态 → build（新日一行）→ 展开 forward_signals.jsonl → score → 回传 release。
# 每日流水线不重建 dataset v3（不跑 build_dataset5_resume.py），特征公式全部由 p4_build_day.py 复用 build_dataset5.py。
set -u
set -o pipefail
export PYTHONUNBUFFERED=1

ROOT="$PWD"
SP="$ROOT/sp"
DL="$ROOT/dl"
REPO="qqq-mz/muse-compute"
mkdir -p "$SP/data" "$SP/registry" results dl

command -v gh >/dev/null 2>&1 || { echo "缺少 gh（GitHub CLI）"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "缺少 python3"; exit 1; }

# release view：0=存在，2=确认不存在，其他=查询失败。
release_view_state() {
  local tag="$1"
  local json_out="$2"
  local err_out="$3"
  if gh release view "$tag" --repo "$REPO" --json assets >"$json_out" 2>"$err_out"; then
    return 0
  fi
  if grep -qiE \
    'release not found|HTTP(/[0-9.]+)?[[:space:]]+404|status[[:space:]]*code:[[:space:]]*404' \
    "$err_out"; then
    return 2
  fi
  cat "$err_out" >&2
  return 1
}

# release asset 查询：0=存在，2=确认不存在，其他=查询失败。
# 参数依次为 release assets JSON 路径、asset 名。
forward_asset_state() {
  python3 - "$1" "$2" <<'PY'
import json
import sys

asset_json, wanted = sys.argv[1:3]
try:
    with open(asset_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
except Exception as e:
    print(f"解析 release assets 失败: {e}", file=sys.stderr)
    sys.exit(1)

assets = payload.get("assets")
if not isinstance(assets, list):
    print("release assets JSON 结构非法", file=sys.stderr)
    sys.exit(1)

for item in assets:
    if isinstance(item, dict) and item.get("name") == wanted:
        sys.exit(0)
sys.exit(2)
PY
}

{
  echo "utc: $(date -u +%FT%TZ)"
  echo "cpus: $(nproc)"
  free -m
  df -h . | tail -1
  python3 --version
  echo "P4_DATE=${P4_DATE:-<auto: daily_k 最新日>}"
  echo "P4_TEST_DATE=${P4_TEST_DATE:-<none>}"
} | tee results/specs.txt

echo "=== copy step B scripts ==="
cp sp_src/p4_build_day.py sp_src/p4_score.py "$SP/" || { echo "COPY SCRIPTS FAIL"; exit 1; }

echo "=== download data from release sp-data-v3 ==="
gh release download sp-data-v3 --repo "$REPO" --pattern "daily_k_full.parquet" --dir "$DL" \
  || { echo "DOWNLOAD daily_k_full.parquet FAIL"; exit 1; }
gh release download sp-data-v3 --repo "$REPO" --pattern "aux.tar.gz" --dir "$DL" \
  || { echo "DOWNLOAD aux.tar.gz FAIL"; exit 1; }
cp -f "$DL/daily_k_full.parquet" "$SP/data/daily_k_full.parquet" || { echo "COPY daily_k FAIL"; exit 1; }
tar -xzf "$DL/aux.tar.gz" -C "$SP/data" || { echo "EXTRACT aux FAIL"; exit 1; }
# aux 内应含 labels_h.parquet（缺失即 exit 1）。
if [ ! -f "$SP/data/labels_h.parquet" ]; then
  hit="$(find "$SP/data" -type f -name "labels_h.parquet" 2>/dev/null | head -1)"
  if [ -n "$hit" ]; then
    cp -f "$hit" "$SP/data/labels_h.parquet" || { echo "COPY labels_h FAIL"; exit 1; }
  else
    echo "AUX MISSING labels_h.parquet"
    exit 1
  fi
fi
# aux 内的 mkt_features.parquet 先保留，随后由直连 asset 覆盖。
if [ ! -f "$SP/data/mkt_features.parquet" ]; then
  hit="$(find "$SP/data" -type f -name "mkt_features.parquet" 2>/dev/null | head -1)"
  if [ -n "$hit" ]; then
    cp -f "$hit" "$SP/data/mkt_features.parquet" || { echo "COPY mkt_features FAIL"; exit 1; }
  fi
fi
# 直连 asset 仅在确认存在时覆盖 aux 版本；查询失败必须终止。
echo "=== resolve mkt_features.parquet source from sp-data-v3 ==="
release_view_state sp-data-v3 \
  "$DL/sp-data-v3-assets.json" "$DL/sp-data-v3-view.err"
SP_DATA_RELEASE_RC=$?
case "$SP_DATA_RELEASE_RC" in
  0)
    forward_asset_state "$DL/sp-data-v3-assets.json" "mkt_features.parquet"
    MKT_ASSET_RC=$?
    case "$MKT_ASSET_RC" in
      0)
        rm -f "$DL/mkt_features.parquet"
        gh release download sp-data-v3 --repo "$REPO" --pattern "mkt_features.parquet" --dir "$DL" \
          || { echo "DOWNLOAD mkt_features.parquet FAIL"; exit 1; }
        [ -f "$DL/mkt_features.parquet" ] \
          || { echo "DOWNLOADED mkt_features.parquet MISSING"; exit 1; }
        cp -f "$DL/mkt_features.parquet" "$SP/data/mkt_features.parquet" \
          || { echo "COPY mkt_features direct asset FAIL"; exit 1; }
        echo "MKT_FEATURES SOURCE=direct asset"
        ;;
      2)
        if [ ! -f "$SP/data/mkt_features.parquet" ]; then
          echo "AUX MISSING mkt_features.parquet"
          exit 1
        fi
        echo "MKT_FEATURES SOURCE=aux fallback (direct asset confirmed missing)"
        ;;
      *)
        echo "ASSET LOOKUP mkt_features.parquet FAIL"
        exit 1
        ;;
    esac
    ;;
  2)
    if [ ! -f "$SP/data/mkt_features.parquet" ]; then
      echo "AUX MISSING mkt_features.parquet"
      exit 1
    fi
    echo "MKT_FEATURES SOURCE=aux fallback (sp-data-v3 confirmed missing)"
    ;;
  *)
    echo "RELEASE LOOKUP sp-data-v3 FAIL"
    exit 1
    ;;
esac
# adjustment_factors.parquet：aux 内没有则从 sp-data-v3 另下同名直接 asset；仍缺失即 exit 1
if [ ! -f "$SP/data/adjustment_factors.parquet" ]; then
  hit="$(find "$SP/data" -type f -name "adjustment_factors.parquet" 2>/dev/null | head -1)"
  [ -n "$hit" ] && cp -f "$hit" "$SP/data/adjustment_factors.parquet"
fi
if [ ! -f "$SP/data/adjustment_factors.parquet" ]; then
  echo "aux 内无 adjustment_factors.parquet，改从 sp-data-v3 直连 asset 下载"
  gh release download sp-data-v3 --repo "$REPO" --pattern "adjustment_factors.parquet" --dir "$DL" \
    || { echo "DOWNLOAD adjustment_factors.parquet FAIL"; exit 1; }
  cp -f "$DL/adjustment_factors.parquet" "$SP/data/adjustment_factors.parquet" \
    || { echo "COPY adjustment_factors FAIL"; exit 1; }
fi
for f in daily_k_full.parquet mkt_features.parquet labels_h.parquet adjustment_factors.parquet; do
  [ -f "$SP/data/$f" ] || { echo "DATA MISSING $f"; exit 1; }
done

echo "=== pip install (pinned versions; failure is fatal) ==="
if ! python3 -m pip install -q "duckdb==2.0.1" "pandas==3.1.2" "pyarrow==26.0.1" "numpy==2.5.5" \
  "lightgbm==4.7.0" "scikit-learn==1.9.1"; then
  echo "PIP INSTALL FAIL"
  exit 1
fi
python3 -c "import duckdb, pandas, pyarrow, numpy, lightgbm, sklearn; print('deps ok')" \
  2>&1 | tee results/deps.txt
DEP_PIPE_RC=("${PIPESTATUS[@]}")
DEP_RC="${DEP_PIPE_RC[0]}"
DEP_TEE_RC="${DEP_PIPE_RC[1]}"
if [ "$DEP_RC" -ne 0 ] || [ "$DEP_TEE_RC" -ne 0 ]; then
  echo "DEPENDENCY IMPORT FAIL (python=$DEP_RC tee=$DEP_TEE_RC)"
  exit 1
fi

echo "=== download frozen model v1.2 from release sp-p4-model ==="
gh release download sp-p4-model --repo "$REPO" --pattern "p4_model_v1.2.pkl" --dir "$SP" \
  || { echo "MODEL DOWNLOAD FAIL"; exit 1; }
gh release download sp-p4-model --repo "$REPO" --pattern "p4_model_manifest_v1.2.json" --dir "$SP" \
  || { echo "MANIFEST DOWNLOAD FAIL"; exit 1; }
ls -la "$SP/p4_model_v1.2.pkl" "$SP/p4_model_manifest_v1.2.json"

P4_DATE="${P4_DATE:-}"
P4_TEST_DATE="${P4_TEST_DATE:-}"
if [ -n "$P4_TEST_DATE" ]; then
  MODE="test"
  DATE="$P4_TEST_DATE"
else
  MODE="prod"
  DATE="$P4_DATE"
fi

echo "=== download forward tracking state from release sp-p4-forward ==="
if [ "$MODE" = "test" ]; then
  # 自测只使用独立文件，不读取或写入受管 forward 状态。
  echo "SELF-TEST MODE: 使用独立 forward_signals_test.jsonl / forward_scores_test.jsonl"
  : > "$SP/forward_signals_test.jsonl" || { echo "CREATE forward_signals_test FAIL"; exit 1; }
  : > "$SP/forward_scores_test.jsonl" || { echo "CREATE forward_scores_test FAIL"; exit 1; }
else
  release_view_state sp-p4-forward \
    "$DL/sp-p4-forward-assets.json" "$DL/sp-p4-forward-view.err"
  RELEASE_RC=$?
  case "$RELEASE_RC" in
    0)
      for ASSET in forward_signals.jsonl forward_scores.jsonl; do
        forward_asset_state "$DL/sp-p4-forward-assets.json" "$ASSET"
        ASSET_RC=$?
        case "$ASSET_RC" in
          0)
            gh release download sp-p4-forward --repo "$REPO" --pattern "$ASSET" --dir "$SP" \
              || { echo "DOWNLOAD $ASSET FAIL"; exit 1; }
            [ -f "$SP/$ASSET" ] || { echo "DOWNLOADED $ASSET MISSING"; exit 1; }
            ;;
          2)
            if [ "$ASSET" = "forward_signals.jsonl" ]; then
              echo "FORWARD_SIGNALS MISSING: release sp-p4-forward 存在但 forward_signals.jsonl 已确认不存在；拒绝从空状态继续"
              exit 1
            fi
            echo "WARNING: forward_scores.jsonl 已确认不存在，将从空评分状态重建（历史评分不可恢复）"
            : > "$SP/$ASSET" || { echo "CREATE $ASSET FAIL"; exit 1; }
            ;;
          *)
            echo "ASSET LOOKUP $ASSET FAIL"
            exit 1
            ;;
        esac
      done
      ;;
    2)
      echo "release sp-p4-forward 已确认不存在，两个状态资产从空开始"
      : > "$SP/forward_signals.jsonl" || { echo "CREATE forward_signals.jsonl FAIL"; exit 1; }
      : > "$SP/forward_scores.jsonl" || { echo "CREATE forward_scores.jsonl FAIL"; exit 1; }
      ;;
    *)
      echo "RELEASE LOOKUP sp-p4-forward FAIL"
      exit 1
      ;;
  esac
fi

echo "=== resolve signal date ==="
DATE="$(python3 - "$DATE" "$SP/data/daily_k_full.parquet" <<'PY'
import sys
import duckdb
import pandas as pd

want = (sys.argv[1] or "").strip()
path = sys.argv[2]
con = duckdb.connect()
cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()]
if "date_ms" in cols:
    date_col = "date_ms"
elif "date" in cols:
    date_col = "date"
else:
    print("daily_k_full.parquet 既无 date_ms 也无 date 列", file=sys.stderr)
    sys.exit(1)

def to_date(ms):
    return pd.to_datetime([ms], unit="ms", utc=True).tz_convert("Asia/Shanghai")[0].date()

if want:
    try:
        ts = pd.Timestamp(want)
    except Exception as e:
        print(f"DATE 解析失败（需 YYYY-MM-DD）: {want} ({e})", file=sys.stderr)
        sys.exit(2)
    if ts.tzinfo is None:
        ts = ts.tz_localize("Asia/Shanghai")
    if ts.strftime("%Y-%m-%d") != want:
        print(f"DATE 格式非法（需 YYYY-MM-DD）: {want}", file=sys.stderr)
        sys.exit(2)
    if date_col == "date_ms":
        lo = int(ts.timestamp() * 1000)
        hi = int((ts + pd.Timedelta(days=1)).timestamp() * 1000)
        n = con.execute(
            f"SELECT count(*) FROM read_parquet('{path}') WHERE date_ms >= {lo} AND date_ms < {hi}"
        ).fetchone()[0]
    else:
        n = con.execute(
            f"SELECT count(*) FROM read_parquet('{path}') WHERE CAST(date AS DATE) = DATE '{want}'"
        ).fetchone()[0]
    if not n:
        print(f"DATE {want} 不在 daily_k_full.parquet 内（该日无行情）", file=sys.stderr)
        sys.exit(1)
    print(want)
else:
    if date_col == "date_ms":
        mx = con.execute(f"SELECT max(date_ms) FROM read_parquet('{path}')").fetchone()[0]
        if mx is None:
            print("daily_k_full.parquet 为空", file=sys.stderr)
            sys.exit(1)
        print(to_date(mx).isoformat())
    else:
        mx = con.execute(f"SELECT max(CAST(date AS DATE)) FROM read_parquet('{path}')").fetchone()[0]
        if mx is None:
            print("daily_k_full.parquet 为空", file=sys.stderr)
            sys.exit(1)
        print(mx.isoformat())
PY
)" || exit $?
echo "mode=$MODE date=$DATE"

# 硬下限（P4_prereg.md §5）：正式模式日期 < 2026-12-07 一律拒绝执行 exit 2，且不落盘任何信号
if [ "$MODE" = "prod" ]; then
  if [[ "$DATE" < "2026-12-07" ]]; then
    echo "SIGNAL DATE $DATE 早于硬下限 2026-12-07（P4_prereg.md §5）：拒绝执行，不落盘任何信号"
    exit 2
  fi
fi
YMD="${DATE//-/}"

echo "=== build day (mode=$MODE): p4_build_day.py --date $DATE ==="
cd "$SP"
if [ "$MODE" = "test" ]; then
  BUILD_ARGS=(--date "$DATE" --allow-pre-floor)
else
  BUILD_ARGS=(--date "$DATE")
fi
python3 -u p4_build_day.py "${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}" 2>&1 | tee "$ROOT/results/p4_build_day.log"
BUILD_PIPE_RC=("${PIPESTATUS[@]}")
BUILD_RC="${BUILD_PIPE_RC[0]}"
BUILD_TEE_RC="${BUILD_PIPE_RC[1]}"
cd "$ROOT"
if [ "$BUILD_RC" -ne 0 ] || [ "$BUILD_TEE_RC" -ne 0 ]; then
  # exit 2 仅在构建日志明确命中硬下限拒绝时按 REFUSED 处理；其他配置失败均为 BUILD FAIL。
  if [ "$BUILD_TEE_RC" -eq 0 ] && [ "$BUILD_RC" -eq 2 ] && grep -Fq "HARD_FLOOR_REFUSED" "$ROOT/results/p4_build_day.log"; then
    if [ "$MODE" = "test" ]; then
      echo "BUILD REFUSED (exit 2)：信号日早于硬下限 2026-12-07（P4_prereg.md §5），自测不产出信号"
    else
      echo "BUILD REFUSED (exit 2)：信号日早于硬下限 2026-12-07（P4_prereg.md §5），拒绝执行、不落盘"
    fi
    exit 2
  fi
  echo "BUILD FAIL (python=$BUILD_RC tee=$BUILD_TEE_RC)"
  if [ -f "$ROOT/results/p4_build_day.log" ]; then
    echo "--- p4_build_day failure log ---"
    cat "$ROOT/results/p4_build_day.log" >&2
  fi
  exit 1
fi

echo "=== collect build artifacts ==="
SIG_JSON="$(find "$SP" -type f -name "signals_day_${YMD}.json" 2>/dev/null | head -1)"
[ -n "$SIG_JSON" ] || SIG_JSON="$(find "$ROOT" -maxdepth 3 -type f -name "signals_day_${YMD}.json" 2>/dev/null | head -1)"
PRED_PARQUET="$(find "$SP" -type f -name "pred_day_${YMD}.parquet" 2>/dev/null | head -1)"
[ -n "$PRED_PARQUET" ] || PRED_PARQUET="$(find "$ROOT" -maxdepth 3 -type f -name "pred_day_${YMD}.parquet" 2>/dev/null | head -1)"
MKT_UPDATED="$(find "$SP" -type f -name "mkt_features_updated.parquet" 2>/dev/null | head -1)"
[ -n "$MKT_UPDATED" ] || MKT_UPDATED="$(find "$ROOT" -maxdepth 3 -type f -name "mkt_features_updated.parquet" 2>/dev/null | head -1)"
[ -n "$SIG_JSON" ] || { echo "MISSING signals_day_${YMD}.json"; exit 1; }
[ -n "$PRED_PARQUET" ] || { echo "MISSING pred_day_${YMD}.parquet"; exit 1; }
[ -n "$MKT_UPDATED" ] || { echo "MISSING mkt_features_updated.parquet"; exit 1; }
echo "signals: $SIG_JSON"
echo "pred:    $PRED_PARQUET"
echo "mkt:     $MKT_UPDATED"

# build 成功后立即保留验收产物，score 失败时仍可据此验收。
echo "=== keep artifacts in results/ ==="
cp -f "$SIG_JSON" "results/signals_day_${YMD}.json" \
  || { echo "COPY signals_day FAIL"; exit 1; }
cp -f "$PRED_PARQUET" "results/pred_day_${YMD}.parquet" \
  || { echo "COPY pred_day FAIL"; exit 1; }
cp -f "$MKT_UPDATED" results/mkt_features_updated.parquet \
  || { echo "COPY mkt_features_updated FAIL"; exit 1; }

# test 模式发射门真值断言（仅验收日 2026-11-20）：build 产物若偏离冻结门值，立即阻塞，不进入 expand/score。
# 门值裁决 ACCEPT_30（2026-12-08）：31 仍为冻结参考真值、不得把 serve 侧 30 立为新真值、不得静默改真值；日常前瞻不硬套 31，仍执行 p≥0.6 发射阈值及 S1/S3/PRIMARY 规则。
if [ "$MODE" = "test" ] && [ "$DATE" = "2026-11-20" ]; then
  python3 - "$SIG_JSON" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    payload = json.load(f)
p_ge = int(payload["p_ge_0.6"])
p_max = max((s["p"] for s in payload["signals"]), default=None)
primary_n = int(payload["PRIMARY_n"])
s3_n = int(payload["S3_n"])
print(f"GATE CHECK 2026-11-20: p_ge_0.6={p_ge} p_max={p_max} PRIMARY_n={primary_n} S3_n={s3_n}")
ok = (30 <= p_ge <= 32 and p_max is not None and abs(p_max - 0.6454) < 1e-4
      and primary_n == 0 and s3_n == 0)
if not ok:
    print("GATE CHECK FAIL: 发射门真值不符（期望 p_ge_0.6=31±1（冻结参考 31）、p_max=0.6454、PRIMARY_n=0、S3_n=0）", file=sys.stderr)
    sys.exit(1)
if p_ge != 31:
    print(f"GATE CHECK PASS (p_ge_0.6={p_ge}, 冻结参考=31, 容差±1, 差异原因: serve rank 截面池仅用 bars+amt20, 较训练池多 37 行, 边缘票跨过 0.6 台阶)")
else:
    print("GATE CHECK PASS")
PY
  [ $? -ne 0 ] && { echo "GATE CHECK FAIL"; exit 1; }
elif [ "$MODE" = "test" ]; then
  echo "GATE CHECK SKIP: 非验收日 $DATE，不做门值断言"
fi

echo "=== expand signals_day_${YMD}.json -> forward_signals.jsonl (每单元一行, 去重 date+thscode+unit) ==="
if [ "$MODE" = "prod" ]; then
  python3 - "$SIG_JSON" "$SP/forward_signals.jsonl" "$SP/forward_signals.jsonl" \
    "$ROOT/results/forward_signals_new.jsonl" "$DATE" <<'PY'
import json, os, shutil, sys

sig_json, existing, out_path, preview_path, date = sys.argv[1:6]
UNITS = ("PRIMARY", "S3", "S1")

with open(sig_json, "r", encoding="utf-8") as f:
    payload = json.load(f)
if "signals" not in payload:
    print("signals_day 文件缺少 signals 字段", file=sys.stderr)
    sys.exit(1)
day = payload.get("date", date)
if day != date:
    print(f"signals_day 日期不一致: 文件 {day} vs 参数 {date}", file=sys.stderr)
    sys.exit(1)
if "b20" not in payload or "p_up" not in payload:
    print("signals_day 文件缺少 b20 / p_up", file=sys.stderr)
    sys.exit(1)

keys = set()
if os.path.exists(existing):
    with open(existing, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f, 1):
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except Exception as e:
                print(f"{existing} 第 {i} 行不是合法 JSON: {e}", file=sys.stderr)
                sys.exit(1)
            keys.add((rec.get("date"), rec.get("thscode"), rec.get("unit")))

new_lines, seen = [], set()
for row in payload["signals"]:
    code = row.get("thscode")
    if code is None:
        print("signals 行缺少 thscode", file=sys.stderr)
        sys.exit(1)
    if "p" not in row:
        print(f"signals 行缺少 p: {code}", file=sys.stderr)
        sys.exit(1)
    for u in UNITS:
        if u not in row:
            print(f"signals 行缺少单元标记 {u}: {code}", file=sys.stderr)
            sys.exit(1)
        if not bool(row[u]):
            continue
        key = (day, code, u)
        if key in keys or key in seen:
            continue
        seen.add(key)
        b20 = row.get("b20", payload["b20"])
        p_up = row.get("p_up", payload["p_up"])
        new_lines.append(json.dumps({
            "date": day,
            "thscode": code,
            "p": float(row["p"]),
            "unit": u,
            "b20": float(b20),
            "p_up": float(p_up),
        }, ensure_ascii=False))

# 追加前保证已有文件以换行结尾，避免首条新行与旧末行粘连（与 p4_score.py append_scores() 同款守卫）。
if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
    with open(out_path, "rb") as _f:
        _f.seek(-1, os.SEEK_END)
        if _f.read(1) != b"\n":
            with open(out_path, "ab") as _g:
                _g.write(b"\n")
with open(out_path, "a", encoding="utf-8") as f:
    for ln in new_lines:
        f.write(ln + "\n")
with open(preview_path, "w", encoding="utf-8") as f:
    for ln in new_lines:
        f.write(ln + "\n")
print(f"FORWARD_SIGNALS: 新增 {len(new_lines)} 行 -> {out_path}")
PY
  [ $? -ne 0 ] && { echo "EXPAND SIGNALS FAIL"; exit 1; }
else
  # 自测模式仅生成独立副本，不读取受管 forward_signals.jsonl。
  python3 - "$SIG_JSON" "$SP/forward_signals_test.jsonl" \
    "$ROOT/results/forward_signals_preview.jsonl" "$DATE" <<'PY'
import json, sys

sig_json, out_path, preview_path, date = sys.argv[1:5]
UNITS = ("PRIMARY", "S3", "S1")

with open(sig_json, "r", encoding="utf-8") as f:
    payload = json.load(f)
if "signals" not in payload:
    print("signals_day 文件缺少 signals 字段", file=sys.stderr)
    sys.exit(1)
day = payload.get("date", date)
if day != date:
    print(f"signals_day 日期不一致: 文件 {day} vs 参数 {date}", file=sys.stderr)
    sys.exit(1)
if "b20" not in payload or "p_up" not in payload:
    print("signals_day 文件缺少 b20 / p_up", file=sys.stderr)
    sys.exit(1)

new_lines, seen = [], set()
for row in payload["signals"]:
    code = row.get("thscode")
    if code is None or "p" not in row:
        print(f"signals 行缺少 thscode / p: {code}", file=sys.stderr)
        sys.exit(1)
    for u in UNITS:
        if u not in row:
            print(f"signals 行缺少单元标记 {u}: {code}", file=sys.stderr)
            sys.exit(1)
        if not bool(row[u]):
            continue
        key = (day, code, u)
        if key in seen:
            continue
        seen.add(key)
        new_lines.append(json.dumps({
            "date": day,
            "thscode": code,
            "p": float(row["p"]),
            "unit": u,
            "b20": float(row.get("b20", payload["b20"])),
            "p_up": float(row.get("p_up", payload["p_up"])),
        }, ensure_ascii=False))

with open(out_path, "w", encoding="utf-8") as f:
    for ln in new_lines:
        f.write(ln + "\n")
with open(preview_path, "w", encoding="utf-8") as f:
    for ln in new_lines:
        f.write(ln + "\n")
print(f"FORWARD_SIGNALS(TEST): 副本新增 {len(new_lines)} 行 -> {out_path}（未读取受管 forward_signals.jsonl）")
PY
  [ $? -ne 0 ] && { echo "EXPAND SIGNALS FAIL"; exit 1; }
fi

# 展开完成后、score 前保留状态文件，score 失败时仍由 results/ 收件。
echo "=== keep forward artifacts in results/ ==="
if [ "$MODE" = "prod" ]; then
  cp -f "$SP/forward_signals.jsonl" results/forward_signals.jsonl \
    || { echo "COPY forward_signals FAIL"; exit 1; }
  cp -f "$SP/forward_scores.jsonl" results/forward_scores.jsonl \
    || { echo "COPY forward_scores FAIL"; exit 1; }
else
  cp -f "$SP/forward_signals_test.jsonl" results/forward_signals_test.jsonl \
    || { echo "COPY forward_signals_test FAIL"; exit 1; }
  cp -f "$SP/forward_scores_test.jsonl" results/forward_scores_test.jsonl \
    || { echo "COPY forward_scores_test FAIL"; exit 1; }
fi

echo "=== score matured signals (p4_score.py) ==="
cd "$SP"
if [ "$MODE" = "test" ]; then
  SCORE_TARGET="$SP/forward_signals_test.jsonl"
  SCORE_SCORES="$SP/forward_scores_test.jsonl"
else
  SCORE_TARGET="$SP/forward_signals.jsonl"
  SCORE_SCORES="$SP/forward_scores.jsonl"
fi
SCORE_ARGS=(--signals "$SCORE_TARGET" --scores "$SCORE_SCORES")
if [ "$MODE" = "test" ]; then
  SCORE_ARGS+=(--allow-pre-floor)
fi
python3 -u p4_score.py "${SCORE_ARGS[@]}" \
  2>&1 | tee "$ROOT/results/p4_score.log"
SCORE_PIPE_RC=("${PIPESTATUS[@]}")
SCORE_RC="${SCORE_PIPE_RC[0]}"
SCORE_TEE_RC="${SCORE_PIPE_RC[1]}"
cd "$ROOT"
if [ "$SCORE_RC" -ne 0 ] || [ "$SCORE_TEE_RC" -ne 0 ]; then
  if [ "$SCORE_TEE_RC" -eq 0 ] && \
     [ "$SCORE_RC" -eq 2 ] && \
     grep -Fq "早于硬下限" "$ROOT/results/p4_score.log"; then
    echo "SCORE REFUSED (exit 2)：信号日早于硬下限 2026-12-07（P4_prereg.md §5）"
    exit 2
  fi
  echo "SCORE FAIL (python=$SCORE_RC tee=$SCORE_TEE_RC)"
  exit 1
fi

# score 成功后回拷最终评分文件到 results/（score 前复制保留的是旧状态）。
if [ "$MODE" = "prod" ]; then
  cp -f "$SP/forward_scores.jsonl" results/forward_scores.jsonl || { echo "COPY final forward_scores FAIL"; exit 1; }
else
  cp -f "$SP/forward_scores_test.jsonl" results/forward_scores_test.jsonl || { echo "COPY final forward_scores_test FAIL"; exit 1; }
fi

if [ "$MODE" = "prod" ]; then
  echo "=== upload mkt_features_updated.parquet as mkt_features.parquet to sp-data-v3 ==="
  cp -f "$MKT_UPDATED" "$SP/data/mkt_features.parquet" || { echo "COPY mkt_features FAIL"; exit 1; }
  gh release upload sp-data-v3 --repo "$REPO" --clobber "$SP/data/mkt_features.parquet" \
    || { echo "UPLOAD mkt_features FAIL"; exit 1; }

  echo "=== upload forward assets to release sp-p4-forward ==="
  release_view_state sp-p4-forward \
    "$DL/sp-p4-forward-assets-upload.json" "$DL/sp-p4-forward-view-upload.err"
  RELEASE_RC=$?
  case "$RELEASE_RC" in
    0)
      ;;
    2)
      gh release create sp-p4-forward --repo "$REPO" \
        --title "P4 forward signals" \
        --notes "P4 forward paper-tracking signals and scores (P4_prereg.md). Append-only." \
        || { echo "RELEASE CREATE sp-p4-forward FAIL"; exit 1; }
      ;;
    *)
      echo "RELEASE LOOKUP sp-p4-forward FAIL"
      exit 1
      ;;
  esac

  # 固定顺序逐文件上传：信号先落盘，后续失败不影响已上传信号。
  FORWARD_UPLOAD_PATHS=(
    "$SP/forward_signals.jsonl"
    "$SIG_JSON"
    "$PRED_PARQUET"
    "$SP/forward_scores.jsonl"
  )
  FORWARD_UPLOAD_NAMES=(
    "forward_signals.jsonl"
    "signals_day_${YMD}.json"
    "pred_day_${YMD}.parquet"
    "forward_scores.jsonl"
  )
  for UPLOAD_INDEX in "${!FORWARD_UPLOAD_PATHS[@]}"; do
    UPLOAD_PATH="${FORWARD_UPLOAD_PATHS[$UPLOAD_INDEX]}"
    UPLOAD_NAME="${FORWARD_UPLOAD_NAMES[$UPLOAD_INDEX]}"
    if [ ! -f "$UPLOAD_PATH" ]; then
      echo "UPLOAD $UPLOAD_NAME FAIL"
      exit 1
    fi
    if [ "$UPLOAD_NAME" = "forward_scores.jsonl" ] && [ ! -s "$UPLOAD_PATH" ]; then
      echo "SKIP upload forward_scores.jsonl (empty, no matured scores yet)"
      continue
    fi
    if ! gh release upload sp-p4-forward --repo "$REPO" --clobber "$UPLOAD_PATH"; then
      echo "UPLOAD $UPLOAD_NAME FAIL"
      exit 1
    fi
  done

  # 验收（作者自述）：bash -n 通过；本地使用 stub gh 模拟确认评分文件为空时跳过且 exit 0、
  # 其余三个文件仍依次上传；模拟任一非空文件上传失败时打印对应 UPLOAD <文件名> FAIL 且 exit 1。
else
  echo "SELF-TEST MODE: 不上传任何 release 资产，不读写受管 forward_signals.jsonl / forward_scores.jsonl，产物仅留在 results/ 供验收比对"
fi

rm -rf "$DL"
echo "P4_DAILY DONE $(date -u +%FT%TZ)"
