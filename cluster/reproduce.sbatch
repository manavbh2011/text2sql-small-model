#!/bin/bash
#SBATCH -J t2s_repro
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a4000|a4500|rtx_4000_ada|a40|rtx_5080|a100_40gb|a100_80gb|h100_94gb"
#SBATCH -c 8
#SBATCH --mem=32000
#SBATCH -t 02:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/reproduce_%j.out
# Merge the adapter, then re-run src.evaluate's greedy decoding on all of BIRD dev (check #1).
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=$ROOT/models/bird-values-synsql30k
[ -f $MODEL/config.json ] || { echo "merged model missing"; exit 1; }
mkdir -p $ROOT/results
R=$ROOT/results/bird_values-synsql30k_greedy_reproduce.json
python -m src.evaluate --model $MODEL --benchmark bird --split validation --limit 0 \
    --max-input-length 4096 --schema-format values --database-dir data/raw/bird/dev_databases \
    --output $R > /dev/null
bash cluster/official.sh $R
echo REPRO_DONE
