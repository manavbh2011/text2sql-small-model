#!/bin/bash
#SBATCH -J t2s_untuned
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a40|a100_40gb|a100_80gb|h100_94gb|a4500|rtx_4000_ada|a4000"
#SBATCH -c 8
#SBATCH --mem=48000
#SBATCH -t 01:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/untuned_%j.out
# Usage: sbatch cluster/untuned.sbatch Qwen/Qwen3.5-9B qwen3.5-9b
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "from huggingface_hub import snapshot_download as d; print(d('$1'))" 2>&1 | tail -1
export HF_HUB_OFFLINE=1
R=$ROOT/results/bird_untuned_$2_validation.json
python -m src.untuned_baseline --model $1 --output $R --dtype ${3:-bfloat16} --tensor-parallel-size ${4:-1} "${@:5}" 2>&1 | grep -vE "it/s\]|INFO|WARNING" | tail -40
bash cluster/official.sh $R
echo UNTUNED_DONE
