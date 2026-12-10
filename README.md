# Small-Model Text-to-SQL on BIRD

This repository fine-tunes Qwen3.5-0.8B with LoRA for text-to-SQL on the BIRD benchmark and adds inference-time methods that check and select its answers. On BIRD dev (1,534 questions, official execution-accuracy script), the fine-tuned model reaches 47.20% with a single greedy answer. With 16 sampled candidates, SQL repairs, execution voting, a non-empty-result rule and a learned verifier, it reaches 57.24%.

| System | BIRD dev accuracy |
|---|---|
| Untuned Qwen3.5-0.8B | 5.28% |
| Fine-tuned Qwen3.5-0.8B, greedy | 47.20% |
| Untuned Qwen3.5-9B | 50.46% |
| Fine-tuned 0.8B + repairs, voting, verifier | 57.24% |
| Claude Opus 5.5 | 82.53% |

The trained adapters are on Hugging Face:

- SQL generator: https://huggingface.co/hmn2av/qwen3.5-0.8b-bird-text2sql-lora
- Verifier: https://huggingface.co/hmn2av/qwen3.5-0.8b-bird-text2sql-verifier-lora

## Repository layout

```text
src/        training, evaluation, inference pipeline and baselines (run as python -m src.<name>)
cluster/    Slurm job scripts used for the final runs on the UVA CS cluster
tests/      unit tests
results/    evaluation outputs from the training experiments and the official BIRD scorer
configs/    settings of the first Spider baseline
data/raw/   datasets are downloaded here (not tracked)
outputs/    checkpoints are written here (not tracked)
```

The main modules:

| Module | Purpose |
|---|---|
| `src/data.py` | Builds prompts from a question, its evidence and the database schema |
| `src/download_bird.py` | Downloads BIRD train/dev questions, schemas and dev databases |
| `src/column_values.py` | Stores two sample values per column for the `values` schema format |
| `src/prepare_synsql.py` | Samples a SynSQL-2.5M subset in the BIRD row format |
| `src/train.py` | Full or LoRA fine-tuning |
| `src/merge_adapter.py` | Merges a LoRA adapter into its base model |
| `src/evaluate.py` | Greedy decoding and execution scoring, with optional schema-constrained decoding |
| `src/constrained.py` | Schema-constrained decoding (only names that exist in the database) |
| `src/sql_repair.py` | Repairs of wrong aliases, near-miss column names and filter values |
| `src/repair_predictions.py` | Applies the repairs to a saved result and re-scores it |
| `src/sample_vote.py` | Generates 16 candidates per question and votes on their execution results |
| `src/verifier.py` | Builds data for, trains, scores with and selects with the learned verifier |
| `src/untuned_baseline.py` | Untuned Qwen baselines with the same schema text and scoring |
| `src/llm_baseline.py` | Claude baseline with token and cost accounting |
| `results/bird_official_eval/` | The official BIRD evaluation script and a converter for our result files |

## Setup

Python 3.10 to 3.12.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Candidate generation uses vLLM, which needs a Linux machine with a CUDA GPU (`pip install vllm`). The other steps also run with Hugging Face Transformers (`--backend hf`), more slowly.

## Data

```bash
python -m src.download_bird
```

This installs BIRD's train and dev questions, the combined `tables.json` and the dev databases under `data/raw/bird`. It uses the official dev release (`dev_20240627`). The BIRD train databases are not included because they are needed only for the sample values of training prompts and for the verifier's training data. They are in the official train archive from https://bird-bench.github.io/.

Sample column values for the `values` schema format:

```bash
python -m src.column_values --tables data/raw/bird/tables.json \
    --database-dirs data/raw/bird/dev_databases <path to BIRD train_databases>
```

SynSQL-2.5M (https://huggingface.co/datasets/seeklhy/SynSQL-2.5M): place its `data.json` and `tables.json` in `data/raw/synsql/`, then sample 30,000 examples:

```bash
python -m src.prepare_synsql
```

## Using the released adapters

```bash
hf download hmn2av/qwen3.5-0.8b-bird-text2sql-lora --local-dir outputs/bird-values-synsql30k-adapter
python -m src.merge_adapter --adapter outputs/bird-values-synsql30k-adapter \
    --output outputs/bird-values-synsql30k
```

The merged directory works with `src.evaluate`, `src.sample_vote` and vLLM like any other checkpoint. The verifier adapter was trained on top of this merged generator; `src.merge_adapter --adapter <verifier adapter> --base outputs/bird-values-synsql30k` gives the merged verifier that `src.verifier score` expects.

## Training

The released generator was trained with:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --benchmark bird --schema-format values \
    --extra-train data/raw/synsql/train_30k.json data/raw/synsql/tables_30k.json \
    --lora-rank 16 --learning-rate 2e-4 --epochs 1 --batch-size 1 \
    --gradient-accumulation-steps 4 --max-input-length 4096 --seed 42 \
    --output-dir outputs/bird-values-synsql30k
```

Training examples whose prompts exceed `--max-input-length` are dropped (474 of 39,428). The run took 5.9 hours on one RTX 4000 Ada. `run_metadata.json` in the output directory records the settings and losses. The adapter alone is saved under `adapter/`.

## Evaluation

Greedy decoding on all of BIRD dev:

```bash
python -m src.evaluate --model outputs/bird-values-synsql30k --benchmark bird \
    --split validation --limit 0 --schema-format values --max-input-length 4096 \
    --database-dir data/raw/bird/dev_databases --output results/greedy.json
```

Add `--schema-constrained` for schema-constrained decoding. `src.evaluate` reports `set_execution_accuracy`, BIRD's metric. Two of the 1,534 reference queries exceed the 30-second timeout on some machines; our evaluator leaves them out of the denominator, while the official script counts them as wrong. All accuracies above are from the official script:

```bash
python results/bird_official_eval/prepare.py data/raw/bird/dev.json results/greedy.json results/greedy_official
python results/bird_official_eval/evaluation.py --predicted_sql_path results/greedy_official/ \
    --ground_truth_path results/greedy_official/ --data_mode dev \
    --db_root_path data/raw/bird/dev_databases/ --num_cpus 8 --meta_time_out 30 \
    --diff_json_path data/raw/bird/dev.json
```

`cluster/official.sh <result json>` runs both steps.

Repairs on a saved result:

```bash
python -m src.repair_predictions --results results/greedy.json --output results/greedy_repaired.json
```

## Candidate pipeline

1. Generate one greedy and 15 sampled candidates per question (temperature 0.8, top-p 0.95):

   ```bash
   python -m src.sample_vote generate --model outputs/bird-values-synsql30k --backend vllm \
       --output results/candidates/dev_n16.jsonl
   ```

2. Repair every candidate, execute them, group candidates with the same result, and pick the largest group, preferring groups that return rows:

   ```bash
   python -m src.sample_vote vote --candidates results/candidates/dev_n16.jsonl \
       --output results/vote16.json
   ```

   `--no-repair` and `--no-nonempty` turn off the repairs and the non-empty rule.

3. Verifier. Its training data comes from 8 candidates per BIRD train question:

   ```bash
   python -m src.sample_vote generate --model outputs/bird-values-synsql30k --backend vllm \
       --split train --num-candidates 8 --output results/candidates/train_n8.jsonl
   python -m src.sample_vote vote --split train --num-candidates 8 \
       --database-dir <path to BIRD train_databases> \
       --candidates results/candidates/train_n8.jsonl --output results/train_vote8.json
   python -m src.verifier data --vote results/train_vote8.json --output results/verifier_data
   python -m src.verifier train --model outputs/bird-values-synsql30k \
       --data results/verifier_data.train.jsonl --output outputs/verifier --max-minutes 60
   ```

   About 10% of the training databases are held out from verifier training. Then score the dev groups and select:

   ```bash
   python -m src.verifier score --model outputs/verifier --vote results/vote16.json \
       --split validation --output results/verifier_scores_dev.json
   python -m src.verifier select --weight 0.5 --dev-vote results/vote16.json \
       --dev-scores results/verifier_scores_dev.json --output results/vote16_verifier.json
   ```

   The selected group maximizes the verifier score, logit(yes) − logit(no), plus 0.5 × log(votes). The weight 0.5 was chosen on the held-out training databases; pass `--train-vote` and `--train-scores` instead of `--weight` to choose it again.

## Baselines

```bash
python -m src.untuned_baseline --model Qwen/Qwen3.5-9B --output results/untuned_9b.json
python -m src.llm_baseline --model claude-opus-5-5 --effort medium --benchmark bird --limit 0 \
    --schema-format values --database-dir data/raw/bird/dev_databases
```

`src.llm_baseline` makes paid API calls and needs `ANTHROPIC_API_KEY`. It caches responses next to the output file.

## Cluster jobs

The final runs used the scripts in `cluster/` on a Slurm cluster. `cluster/env.sh` sets `ROOT`, the directory that holds the environment, caches, data, models and results; change it before submitting jobs. The order used was `setup.sbatch`, `merge.sbatch`, `constrained.sbatch`, `candidates_dev.sbatch`, `vote_dev.sbatch`, `candidates_train.sbatch` (with `vote_shard.sbatch` and `merge_votes.py` to split the train vote into shards) and `verifier.sbatch`. `untuned.sbatch` runs the untuned baselines.

## Tests

```bash
python -m pytest tests
```

## Earlier Spider experiments

The project started on Spider, and the code still supports it (`--benchmark spider`, the default in `src.train` and `src.evaluate`). `python -m src.download_spider_databases` installs the Spider databases, and `src.format_spider_official_eval` converts results for the official test-suite evaluator (https://github.com/taoyds/test-suite-sql-eval). The Spider results are in `results/qwen3.5-0.8b-spider*` and `results/claude-opus-5-5_*`.
