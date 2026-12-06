#!/bin/bash
#SBATCH -J t2s_vote_dev
#SBATCH -p cpu
#SBATCH -c 16
#SBATCH --mem=32000
#SBATCH -t 02:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/vote_dev_%j.out
# Steps 5-6 on BIRD dev, one at a time: vote; + repairs; + non-empty rule. Official score for each.
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
C=$ROOT/results/candidates/dev_n16.jsonl
R=$ROOT/results
python -m src.sample_vote vote --candidates $C --no-repair --no-nonempty --workers 16 --output $R/bird_vote16_validation.json | grep -E '"(oracle_accuracy|greedy_accuracy|set_execution_accuracy)"'
bash cluster/official.sh $R/bird_vote16_validation.json
python -m src.sample_vote vote --candidates $C --no-nonempty --workers 16 --output $R/bird_vote16_repair_validation.json | grep -E '"(oracle_accuracy|set_execution_accuracy)"'
bash cluster/official.sh $R/bird_vote16_repair_validation.json
python -m src.sample_vote vote --candidates $C --workers 16 --output $R/bird_vote16_repair_nonempty_validation.json | grep -E '"(oracle_accuracy|set_execution_accuracy|pick_reasons)"' -A3
bash cluster/official.sh $R/bird_vote16_repair_nonempty_validation.json
echo VOTE_DEV_DONE
