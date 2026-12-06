#!/bin/bash
#SBATCH -J t2s_cand_trn
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a4000|a4500|rtx_4000_ada|a40|rtx_5080|a100_40gb|a100_80gb|h100_94gb"
#SBATCH -c 16
#SBATCH --mem=48000
#SBATCH -t 03:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/candidates_train_%j.out
# Verifier data, step 1: 1 greedy + 7 sampled candidates per BIRD train question, then execute
# and label them against the gold SQL (the vote output records greedy and oracle accuracy).
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=$ROOT/models/bird-values-synsql30k
C=$ROOT/results/candidates/train_n8.jsonl
python -m src.sample_vote generate --model $MODEL --backend vllm --split train --num-candidates 8 --output $C
python -m src.sample_vote vote --split train --database-dir $ROOT/data/bird_train/train/train_databases \
    --candidates $C --num-candidates 8 --workers 16 --output $ROOT/results/train_vote8.json \
    | grep -E '"(oracle_accuracy|greedy_accuracy|set_execution_accuracy|pick_reasons|vote_wall_seconds)"' -A3
echo CAND_TRAIN_DONE
