#!/bin/bash
#SBATCH -J t2s_setup
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=16000
#SBATCH -t 03:00:00
#SBATCH -o /bigtemp/hmn2av/text2sql-nathan/logs/setup_%j.out
set -euo pipefail
source /bigtemp/hmn2av/text2sql-nathan/code/cluster/env.sh
module load miniforge
mkdir -p $XDG_CACHE_HOME $HF_HOME
if [ ! -x $ENV/bin/python ]; then conda create -y -q -p $ENV python=3.12; fi
$ENV/bin/pip install -q vllm peft sqlglot func_timeout datasets sqlparse ijson tqdm nltk accelerate sentencepiece
$ENV/bin/pip list 2>/dev/null | grep -iE "^(vllm|torch|transformers|peft|flashinfer-python|sqlglot) "
# BIRD dev databases and question files, then the example values used by the prompts.
if [ ! -d data/raw/bird/dev_databases ]; then $ENV/bin/python -m src.download_bird; fi
$ENV/bin/python -m src.column_values --tables data/raw/bird/tables.json \
    --database-dirs data/raw/bird/dev_databases $ROOT/data/bird_train/train/train_databases
$ENV/bin/python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3.5-0.8B'))"
du -sh $ENV $ROOT/.cache
echo SETUP_DONE
