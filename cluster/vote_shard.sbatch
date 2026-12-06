#!/bin/bash
#SBATCH -J t2s_vshard
#SBATCH -p cpu
#SBATCH -c 16
#SBATCH --mem=32000
#SBATCH -t 03:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/vote_shard_%j.out
# Usage: sbatch cluster/vote_shard.sbatch <candidates jsonl> <output json> <split> <num candidates> [extra vote args]
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
DB=data/raw/bird/dev_databases
[ "$3" = train ] && DB=$ROOT/data/bird_train/train/train_databases
python -m src.sample_vote vote --candidates "$1" --output "$2" --split "$3" --num-candidates "$4" \
    --database-dir $DB --workers 16 "${@:5}" | grep -E '"(oracle_accuracy|greedy_accuracy|set_execution_accuracy|vote_wall_seconds)"'
echo SHARD_DONE
