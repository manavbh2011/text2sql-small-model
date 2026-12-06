#!/bin/bash
#SBATCH -J t2s_merge
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16000
#SBATCH -t 00:20:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/merge_%j.out
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
export HF_HUB_OFFLINE=1
MODEL=$ROOT/models/bird-values-synsql30k
[ -f $MODEL/config.json ] || python -m src.merge_adapter --adapter $ROOT/models/bird-values-synsql30k-adapter --output $MODEL
ls $MODEL
echo MERGE_DONE
