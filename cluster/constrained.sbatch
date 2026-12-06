#!/bin/bash
#SBATCH -J t2s_constr
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a4000|a4500|rtx_4000_ada|a40|rtx_5080|a100_40gb|a100_80gb|h100_94gb"
#SBATCH -c 8
#SBATCH --mem=32000
#SBATCH -t 03:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/constrained_%j.out
# Greedy decoding with schema-constrained names on all of BIRD dev, then the repairs on top.
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=$ROOT/models/bird-values-synsql30k
R=$ROOT/results/bird_values-synsql30k_constrained.json
python -m src.evaluate --model $MODEL --benchmark bird --split validation --limit 0 \
    --max-input-length 4096 --schema-format values --database-dir data/raw/bird/dev_databases \
    --schema-constrained --output $R > /dev/null
grep -E '"(constraint_interventions|set_execution_accuracy|prediction_execution_errors|mean_generation_seconds_per_example)"' $R
bash cluster/official.sh $R
python -m src.repair_predictions --results $R --output ${R%.json}_repaired.json > /dev/null
bash cluster/official.sh ${R%.json}_repaired.json
echo CONSTR_DONE
