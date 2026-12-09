#!/bin/bash
# jobs/p4_daily_test.sh —— 步 B 验收自测：test 模式跑 2026-11-20，对发射门真值。
# 用法（worker dispatch）：gh workflow run worker.yml -f job=p4_daily_test.sh
# 行为：export P4_TEST_DATE=2026-11-20 后执行 jobs/p4_daily.sh；test 模式不上传任何
# release 资产、不读写受管 forward 状态，产物仅留 results/ 供验收比对。
# 门值断言（p4_daily.sh 内）：p_ge_0.6==31、|p_max-0.6454|<1e-4、PRIMARY_n==0、S3_n==0，
# 不符则在 expand/score 之前 exit 1。
set -u
export P4_TEST_DATE=2026-11-20
exec bash jobs/p4_daily.sh
