#!/bin/bash
#SBATCH -J t2s_smoke
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a4000|a4500|rtx_4000_ada|a40|rtx_5080|a100_40gb|a100_80gb"
#SBATCH -c 8
#SBATCH --mem=32000
#SBATCH -t 01:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/smoke_%j.out
# End-to-end check on the untuned base model: vLLM sampling, then voting, on 50 dev questions,
# plus the HF backend's greedy answers for comparison with vLLM's.
set -uo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUT=$ROOT/results/smoke
mkdir -p $OUT
python -m src.sample_vote generate --model Qwen/Qwen3.5-0.8B --backend vllm --limit 50 \
    --output $OUT/base_vllm_n16.jsonl
python -m src.sample_vote generate --model Qwen/Qwen3.5-0.8B --backend hf --limit 50 \
    --num-candidates 1 --output $OUT/base_hf_greedy.jsonl
python - <<PY
import json
v=[json.loads(l) for l in open("$OUT/base_vllm_n16.jsonl")]
h=[json.loads(l) for l in open("$OUT/base_hf_greedy.jsonl")]
same=sum(a["candidates"][0]==b["candidates"][0] for a,b in zip(v,h))
print(f"greedy identical between vLLM and HF: {same}/{len(v)}")
print("distinct candidates per question:", [len(set(x["candidates"])) for x in v][:20])
print(json.load(open("$OUT/base_vllm_n16.jsonl.meta.json")))
PY
python -m src.sample_vote vote --candidates $OUT/base_vllm_n16.jsonl --output $OUT/base_vote.json --workers 8 \
    | grep -E '"(oracle_accuracy|greedy_accuracy|set_execution_accuracy|pick_reasons|vote_wall_seconds)"'
echo SMOKE_DONE
