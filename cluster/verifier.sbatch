#!/bin/bash
#SBATCH -J t2s_verifier
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100_80gb|h100_94gb|a100_40gb|a40"
#SBATCH -c 8
#SBATCH --mem=64000
#SBATCH -t 04:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/verifier_%j.out
# Step 7: merge the train vote shards finished by now, build verifier data, train with a deadline, score, select, evaluate.
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
R=$ROOT/results
V=$ROOT/models/verifier
python cluster/merge_votes.py $R/train_vote8.json $(ls $R/shards/train_vote8_part*.json | sort)
python -m src.verifier data --vote $R/train_vote8.json --output $R/verifier_data
# Training must end by 12:10 EST so scoring and evaluation finish well before the 2:30pm cutoff.
LEFT=$(( ( $(date -d "12:10" +%s) - $(date +%s) ) / 60 ))
MAXMIN=$(( LEFT < 150 ? LEFT : 150 ))
echo "training time limit: $MAXMIN minutes"
[ "$MAXMIN" -gt 10 ] || { echo "too late to train the verifier"; exit 1; }
python -m src.verifier train --model $ROOT/models/bird-values-synsql30k --data $R/verifier_data.train.jsonl \
    --output $V --max-minutes $MAXMIN 2>&1 | grep -vE "it/s\]|falling back"
python -m src.verifier score --model $V --vote $R/train_vote8.json --split train --output $R/verifier_scores_train_heldout.json
# The dev vote with repairs + non-empty rule comes from whichever of two jobs finishes first.
DEV=""
for i in $(seq 1 90); do
  for f in $R/bird_vote16_rne_validation.json $R/bird_vote16_repair_nonempty_validation.json; do
    [ -z "$DEV" ] && [ -s $f ] && python -c "import json; json.load(open('$f'))" 2>/dev/null && DEV=$f
  done
  [ -n "$DEV" ] && break; sleep 60
done
[ -n "$DEV" ] || { echo "dev vote not available"; exit 1; }
echo "dev vote: $DEV"
python -m src.verifier score --model $V --vote $DEV --split validation --output $R/verifier_scores_dev.json
python -m src.verifier select --train-vote $R/train_vote8.json --train-scores $R/verifier_scores_train_heldout.json \
    --dev-vote $DEV --dev-scores $R/verifier_scores_dev.json \
    --output $R/bird_vote16_repair_verifier_validation.json | grep -vE '"examples"'
bash cluster/official.sh $R/bird_vote16_repair_verifier_validation.json
echo VERIFIER_DONE
