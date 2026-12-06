#!/bin/bash
# Usage: cluster/official.sh <result json>  -> official BIRD evaluator scores, saved next to it.
set -euo pipefail
RES=$1; OUT=${RES%.json}_official
python results/bird_official_eval/prepare.py data/raw/bird/dev.json "$RES" "$OUT"
python results/bird_official_eval/evaluation.py --predicted_sql_path "$OUT/" --ground_truth_path "$OUT/" \
    --data_mode dev --db_root_path data/raw/bird/dev_databases/ --num_cpus 8 --meta_time_out 30 \
    --diff_json_path data/raw/bird/dev.json > "$OUT/official.txt"
echo "OFFICIAL $(basename $RES): $(grep accuracy "$OUT/official.txt" | tail -1)"
