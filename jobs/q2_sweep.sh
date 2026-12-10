#!/usr/bin/env bash
set -u
set -o pipefail

mkdir -p sp/data results dl || {
    echo "Q2 JOB ERROR: failed to create sp/data, results, or dl"
    exit 1
}

rm -f \
    results/q2_results.json \
    results/q2_results.json.tmp \
    results/q2.log \
    results/q2_status.txt || {
    echo "Q2 JOB ERROR: failed to clear previous Q2 results, log, or status"
    exit 1
}

printf 'Q2_INCOMPLETE\n' > results/q2_status.txt || {
    echo "Q2 JOB ERROR: failed to initialize Q2_INCOMPLETE status"
    exit 1
}

cat > results/specs.txt <<'EOF'
scan=Q2_preregistered_selective_sweep
execution=single_pass_no_retuning
prediction_years=2022,2023,2024,2025,2026

gate_p_ge=0.60,0.65,0.70,0.75,0.80
gate_breadth20=none,>0.50,>0.55
gate_p_up=none,>=0.5,>=0.6
gate_cell_count=45

rank_top=0.5%,1%,2%
rank_cell_count=3
rank_direction_test=corr(p,rank_pct)
rank_direction_high_if=corr>0.5
rank_direction_low_if=corr<-0.5
rank_direction_else=ABORT
rank_shares=reference_only_no_gate

label_file=sp/data/labels_h.parquet
label_return=retA3
label_nan_max_ratio=0.01
agreement_minimum=0.999
agreement_definition_1=yA==(retA3>0.0015)
agreement_definition_2=yA==(retA3>0)
cost_convention_1=retA3-0.0015
cost_convention_2=retA3
EOF

rm -f dl/aux.tar.gz dl/p3_data.tar.gz dl/cpcv_data.tar.gz || {
    echo "Q2 JOB ERROR: failed to clear previous release archives"
    exit 1
}

if ! (
    cd dl || exit 1
    gh release download sp-data-v3 \
        --repo qqq-mz/muse-compute \
        --pattern aux.tar.gz \
        --pattern p3_data.tar.gz \
        --pattern cpcv_data.tar.gz
); then
    echo "Q2 JOB ERROR: gh release download failed"
    exit 1
fi

if [ ! -f dl/aux.tar.gz ] || [ ! -f dl/p3_data.tar.gz ] || [ ! -f dl/cpcv_data.tar.gz ]; then
    echo "Q2 JOB ERROR: required release archives are missing"
    exit 1
fi

rm -f \
    sp/data/mkt_features.parquet \
    sp/data/labels_h.parquet \
    sp/pred_mktdir.parquet \
    sp/predE11_2022.parquet \
    sp/predE11_2023.parquet \
    sp/predE11_2024.parquet \
    sp/predE11_2025.parquet \
    sp/predE11_2026.parquet \
    sp/q2_results.json || {
    echo "Q2 JOB ERROR: failed to remove stale Q2 input or result files"
    exit 1
}

if ! tar -xzf dl/p3_data.tar.gz -C sp/; then
    echo "Q2 JOB ERROR: failed to extract p3_data.tar.gz into sp/"
    exit 1
fi

if ! tar -xzf dl/cpcv_data.tar.gz -C sp/; then
    echo "Q2 JOB ERROR: failed to extract cpcv_data.tar.gz into sp/"
    exit 1
fi

if ! tar -xzf dl/aux.tar.gz -C sp/data; then
    echo "Q2 JOB ERROR: failed to extract aux.tar.gz into sp/data"
    exit 1
fi

for required_file in \
    sp/data/mkt_features.parquet \
    sp/data/labels_h.parquet \
    sp/pred_mktdir.parquet \
    sp/predE11_2022.parquet \
    sp/predE11_2023.parquet \
    sp/predE11_2024.parquet \
    sp/predE11_2025.parquet \
    sp/predE11_2026.parquet
do
    if [ ! -f "$required_file" ]; then
        echo "Q2 JOB ERROR: required extracted file is missing: $required_file"
        exit 1
    fi
done

cp sp_src/q2_sweep.py sp/ || {
    echo "Q2 JOB ERROR: failed to copy sp_src/q2_sweep.py to sp/"
    exit 1
}

cmp -s sp_src/q2_sweep.py sp/q2_sweep.py || {
    echo "Q2 JOB ERROR: copied sp_src/q2_sweep.py does not match sp/q2_sweep.py"
    exit 1
}

if ! python3 -m pip install -q \
    pandas==3.1.2 \
    pyarrow==26.0.1 \
    numpy==2.5.5
then
    echo "Q2 JOB ERROR: fixed-version pip install failed; retrying without versions"
    if ! python3 -m pip install -q pandas pyarrow numpy; then
        echo "Q2 JOB ERROR: unversioned pip install fallback failed"
        exit 1
    fi
fi

rm -f sp/q2_results.json sp/.q2_results.json.tmp || {
    echo "Q2 JOB ERROR: failed to remove stale sp/q2_results.json"
    exit 1
}

if [ -e sp/q2_results.json ]; then
    echo "Q2 JOB ERROR: sp/q2_results.json still exists before analysis"
    exit 1
fi

cd sp || {
    echo "Q2 JOB ERROR: failed to enter sp/"
    exit 1
}

pipeline_ok=0
done_ok=0
copy_ok=0
overall_ok=0

if python3 -u q2_sweep.py 2>&1 | tee ../results/q2.log; then
    pipeline_ok=1
else
    echo "Q2 JOB ERROR: q2_sweep.py failed"
fi

if [ "$pipeline_ok" -eq 1 ]; then
    if grep -q '^Q2 DONE$' ../results/q2.log; then
        done_ok=1
    else
        echo "Q2 JOB ERROR: q2.log does not contain an exact Q2 DONE line"
    fi
fi

if [ "$pipeline_ok" -eq 1 ] &&
   [ "$done_ok" -eq 1 ] &&
   [ -f q2_results.json ]
then
    if rm -f ../results/q2_results.json.tmp &&
       cp q2_results.json ../results/q2_results.json.tmp &&
       mv ../results/q2_results.json.tmp ../results/q2_results.json
    then
        copy_ok=1
    else
        echo "Q2 JOB ERROR: failed to copy q2_results.json to results/"
        rm -f ../results/q2_results.json.tmp
    fi
else
    echo "Q2 JOB ERROR: q2_results.json was not produced by a complete analysis"
fi

if [ "$pipeline_ok" -eq 1 ] &&
   [ "$done_ok" -eq 1 ] &&
   [ "$copy_ok" -eq 1 ]
then
    if printf 'Q2_OK\n' > ../results/q2_status.txt; then
        overall_ok=1
    else
        echo "Q2 JOB ERROR: failed to write Q2_OK status"
        printf 'Q2_INCOMPLETE\n' > ../results/q2_status.txt || true
    fi
else
    printf 'Q2_INCOMPLETE\n' > ../results/q2_status.txt || {
        echo "Q2 JOB ERROR: failed to write Q2_INCOMPLETE status"
    }
fi

echo === Q2 JOB DONE ===
if [ "$overall_ok" -ne 1 ]; then
    exit 1
fi
exit 0
