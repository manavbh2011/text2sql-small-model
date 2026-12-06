#!/bin/bash
#SBATCH -J t2s_cand_dev
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a4000|a4500|rtx_4000_ada|a40|rtx_5080|a100_40gb|a100_80gb|h100_94gb"
#SBATCH -c 8
#SBATCH --mem=32000
#SBATCH -t 03:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/candidates_dev_%j.out
# 1 greedy + 15 sampled candidates per BIRD dev question with vLLM (waits for the merged model).
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=$ROOT/models/bird-values-synsql30k
mkdir -p $ROOT/results/candidates
python -m src.sample_vote generate --model $MODEL --backend vllm \
    --output $ROOT/results/candidates/dev_n16.jsonl
cat $ROOT/results/candidates/dev_n16.jsonl.meta.json
echo CAND_DONE
