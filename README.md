# Small-Model Text-to-SQL

Starter code for a research project on whether supervised fine-tuning (SFT) can improve a small language model's Text-to-SQL performance while keeping inference inexpensive.

## Initial dataset choice

**Spider** is the recommended first benchmark: 7,000 training questions and 1,034 validation questions across multiple databases, with queries ranging from relatively simple to complex. It is a stronger fit than WikiSQL for studying SQL complexity and schema generalization. Dataset: [Hugging Face `xlangai/spider`](https://huggingface.co/datasets/xlangai/spider); official project and evaluator: [taoyds/spider](https://github.com/taoyds/spider).

The Hugging Face dataset provides question, target query, and database ID. To include database schema in each model input, download the schemas from the Spider repository's `evaluation_examples/examples` directory:

```bash
mkdir -p data/raw
curl -fL https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/tables.json \
  -o data/raw/tables.json
python -c "import json; p='data/raw/tables.json'; print(f'{len(json.load(open(p)))} schemas loaded')"
```

The code loads the question/SQL dataset directly from Hugging Face. SQLite databases are separate from that dataset; extract the official Spider archive's `database/` directory to use execution scoring.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation can vary by platform. If `pip install -r requirements.txt` installs an unsuitable PyTorch build, install the appropriate build from [pytorch.org](https://pytorch.org/get-started/locally/) first.

## Quick start

1. Inspect a few examples and check schema coverage:

```bash
python -m src.inspect_data --n 5
```

2. Fine-tune [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) on all 7,000 training examples for three epochs:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B
```

Qwen is a decoder-only model: the prompt and SQL are concatenated, loss is computed only on the SQL and end-of-sequence token, and weights and optimizer state are kept in bfloat16 to reduce memory use for full fine-tuning. If memory runs out, lower `--batch-size` and raise `--gradient-accumulation-steps` to keep the effective batch size. The default learning rate is `2e-5`; T5 runs used `3e-4`, so pass `--learning-rate 3e-4` to reproduce them. T5 checkpoints (`google-t5/t5-small` and the existing `outputs/t5-*` directories) still work with every script, so earlier results stay comparable.

For a quick pipeline smoke test, use a subset instead:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --max-train 1000 --epochs 1
```

To train LoRA adapters instead of all weights, pass a rank. LoRA needs a higher learning rate:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --lora-rank 16 --learning-rate 2e-4 \
  --epochs 1 --output-dir outputs/qwen3.5-0.8b-spider-lora
```

The adapter alone is saved under `adapter/`, and the merged model is saved in the output directory, so `src.evaluate` and `src.compare_models` work unchanged. On Spider, full fine-tuning had its lowest validation loss after the first epoch and overfit after that.

Training saves all epoch checkpoints and restores the checkpoint with the lowest validation loss before writing the final model directory. `run_metadata.json` records the selected checkpoint and loss, training duration, device, model size, parameters, arguments, train metrics, and validation-loss history. To train on the complete shuffled training split, omit `--max-train` (or set it to `7000`); `--max-train 0` selects zero rows and is rejected. For the full-data comparison while monitoring the first 200 validation rows:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --max-eval 200 --epochs 3 \
  --output-dir outputs/qwen3.5-0.8b-spider-full-7k-e3
```

Training writes `run_metadata.json` in the output directory with the training duration, device, model size, parameters, arguments, train metrics, and validation-loss history.

To resume an interrupted run, pass its latest completed checkpoint and keep the original output directory and training arguments:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --max-eval 200 --epochs 3 \
  --output-dir outputs/qwen3.5-0.8b-spider-full-7k-e3 \
  --resume-from-checkpoint outputs/qwen3.5-0.8b-spider-full-7k-e3/checkpoint-1750
```

Check input-length truncation before a schema experiment:

```bash
python -m src.inspect_schema --model Qwen/Qwen3.5-0.8B --limits 512 768 1024
```

For a controlled structured-schema experiment, keep model, data split, seed, input length, and optimization settings fixed; change only the schema format and use a new output directory:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --max-eval 200 --epochs 3 \
  --schema-format structured \
  --output-dir outputs/qwen3.5-0.8b-spider-structured-7k-e3
```

Evaluate it using the same format:

```bash
python -m src.evaluate --model outputs/qwen3.5-0.8b-spider-structured-7k-e3 \
  --split validation --limit 0 --schema-format structured \
  --database-dir data/raw/spider/database \
  --output results/structured_7k_e3_execution.json
```

To test a lower learning rate with early stopping, retain the compact schema and use a separate output directory:

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --max-eval 200 --epochs 5 \
  --learning-rate 1e-5 --early-stopping-patience 1 \
  --output-dir outputs/qwen3.5-0.8b-spider-lr1e-5-early-stop
```

3. Compare model checkpoints on the same complete validation split:

```bash
python -m src.compare_models \
  --models outputs/qwen3.5-0.8b-spider-full-7k-e3 \
    outputs/t5-small-spider-lr1e-4-early-stop \
  --split validation --limit 0 --batch-size 4 \
  --max-input-length 512 --schema-format compact \
  --database-dir data/raw/spider/database \
  --official-evaluator data/raw/test-suite-sql-eval/evaluation.py \
  --official-database-dir data/raw/spider_test_suite/database \
  --tables data/raw/tables.json \
  --output-dir results/small-vs-base
```

The comparison command evaluates every model with the same split, prompt format, token limits, batch size, and databases. It writes each model's predictions and evaluator logs plus a summary `comparison.json` and `comparison.csv`. The summary reports official Test Suite Accuracy and exact-set match when the official evaluator is supplied, along with the project SQLite execution score, inference latency, parameter count, model size, and available training-run metadata. To score Qwen before fine-tuning, pass `Qwen/Qwen3.5-0.8B` itself as a model; decoder-only predictions are cut at the first newline because Spider queries are one line. The comparison script does not train models; it compares already available model IDs or checkpoint directories.

### Cost comparison against a Claude model

`src.llm_baseline` sends the same prompt the small model sees to a Claude model, records billed input and output tokens (output includes thinking tokens) and dollar cost per query, and scores the predictions with the same code as `src.evaluate`. It requires `ANTHROPIC_API_KEY` (or an `ant auth login` profile) and makes paid calls; `--limit` defaults to 20, and `--limit 0` runs the full split. Responses are cached next to the output file, so an interrupted run resumes without paying again.

```bash
python -m src.llm_baseline --model claude-opus-5-5 --effort medium --limit 0 \
  --database-dir data/raw/spider/database \
  --output results/claude-opus-5-5_medium_validation.json
```

`src.cost_comparison` puts a small-model evaluation result and one or more Claude runs side by side. Both report input and output tokens per query, latency, execution accuracy, and official test-suite accuracy (when logs are given). The small model also reports the one-time tokens processed during fine-tuning (mean tokens per training example × examples × epochs). Claude also reports dollar cost per 1,000 queries, with the Batch API discount, and per month. Token counts come from each model's own tokenizer, so they are not directly comparable.

```bash
python -m src.cost_comparison \
  --small-results results/qwen_full_7k_e3_execution.json \
  --small-official-log results/qwen_full_7k_e3_spider_official.log \
  --llm-results results/claude-opus-5-5_medium_validation.json \
  --llm-official-logs results/claude-opus-5-5_official/evaluation.log
```

Download the Spider SQLite databases once:

```bash
python -m src.download_spider_databases
```

This downloads a pinned, checksum-verified 206 MB archive of the official Spider databases from the Hugging Face `HAL-9001/spider-databases` mirror, then installs only the SQLite files under `data/raw/spider/database`. The mirror preserves Spider's CC BY-SA 4.0 license and cites the official dataset.

Enable execution scoring for both models by adding `--database-dir data/raw/spider/database` to the evaluation commands. The evaluator opens databases read-only, restricts SQL to read operations, and applies a per-query timeout. Without this option, execution metrics are reported as unavailable.

## Dataset / prompt format

Input: an explicit text-to-SQL instruction, followed by the English question, database ID, schema, and an SQL output marker. The compact schema lists tables and columns; the structured format additionally marks primary keys and describes foreign-key links.

Target: the reference SQL query.

Schema names are extracted from `tables.json`. If `tables.json` is absent, the scripts warn and fall back to a question-only prompt; this is useful for smoke tests but is not the intended experiment.

## Current evaluation metrics

- **Exact match**: normalized predicted SQL equals normalized reference SQL. This is strict and does not treat semantically equivalent SQL as equal.
- **SQL parse validity**: whether `sqlparse` recognizes a non-empty statement. This is a lightweight sanity check, not a full SQL grammar validator.
- **Execution accuracy** (when `--database-dir` is set): whether prediction and reference return matching SQLite result multisets; row order matters when the reference uses `ORDER BY`. It preserves duplicate rows but does not align projected columns like Spider's official evaluator, so use the official evaluator for final claims.
- **Latency**: average generation time per example.
- **Execution outcome counts**: matches, executable mismatches, prediction errors, and reference errors are reported separately. Their counts account for the complete evaluation denominator.

Exact match and parse validity are not substitutes for execution accuracy. Before making research claims, evaluate using Spider's official test-suite evaluator with its databases and schema files.

### Spider official test-suite evaluation

The official evaluator and test-suite databases are maintained separately from this repository. Set them up once after cloning:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
git clone https://github.com/taoyds/test-suite-sql-eval.git data/raw/test-suite-sql-eval
git -C data/raw/test-suite-sql-eval checkout e97acc546ecbee8fa27fa8dbf025ef61493a876c
```

Download `testsuitedatabases.zip` (about 1.2 GB) from the official [test-suite evaluator instructions](https://github.com/taoyds/test-suite-sql-eval#setting-up), then extract the `database/` directory under `data/raw/spider_test_suite/`:

```bash
mkdir -p data/raw/spider_test_suite
unzip ~/Downloads/testsuitedatabases.zip 'database/*' \
  -d data/raw/spider_test_suite
```

The resulting layout should contain paths such as `data/raw/spider_test_suite/database/concert_singer/concert_singer.sqlite` and the suite databases for that schema. Keep the archive and extracted databases out of Git; they are not included in this repository.

After generating a full Spider validation result with `src.evaluate`, convert it to the official input format and run both official metrics:

```bash
python -m src.format_spider_official_eval \
  --results results/compact_7k_e1_1024_validation.json
python data/raw/test-suite-sql-eval/evaluation.py \
  --gold results/spider_official/gold.txt \
  --pred results/spider_official/predictions.txt \
  --db data/raw/spider_test_suite/database \
  --table data/raw/tables.json \
  --etype all
```

Use the default evaluator settings when reporting Spider's test-suite accuracy. `--plug_value` changes scoring to ignore value prediction and is not appropriate when reporting this model's predicted values. The official evaluation requires the reference SQL and database IDs in the result JSON, so use a labeled split such as validation; Spider test labels are not publicly released.

## Second benchmark: BIRD

[BIRD](https://bird-bench.github.io/) is harder than Spider: 95 large, messy real-world databases, and questions that come with an `evidence` hint (for example what a column code means). It has 9,428 training and 1,534 dev questions; the dev set is used as the `validation` split. Install it once:

```bash
python -m src.download_bird
```

This reads only `train.json` and `train_tables.json` out of the 9 GB official train archive (the train databases are not needed for training), downloads the 346 MB dev archive, and installs everything under `data/raw/bird` (about 1.4 GB). All files are checksum-verified. It uses the official dev release (`dev_20240627`), so scores are comparable with published BIRD results; the November 2025 `bird_sql_dev_20251106` release rewrites many questions and is not used.

Pass `--benchmark bird` to `src.train`, `src.evaluate`, `src.llm_baseline`, and `src.compare_models`. The prompt adds an `Evidence:` line after the question; Spider prompts are unchanged. BIRD schemas are longer, so raise the input limit for the small model (with the compact schema, about 12% of dev prompts exceed 512 Qwen tokens and the longest is about 1,040):

```bash
python -m src.train --model Qwen/Qwen3.5-0.8B --benchmark bird \
  --max-input-length 1536 --output-dir outputs/qwen3.5-0.8b-bird
python -m src.evaluate --model outputs/qwen3.5-0.8b-bird --benchmark bird \
  --limit 0 --max-input-length 1536 \
  --database-dir data/raw/bird/dev_databases \
  --output results/bird_qwen_validation.json
python -m src.llm_baseline --model claude-opus-5-5 --benchmark bird --limit 0 \
  --database-dir data/raw/bird/dev_databases
```

Report `set_execution_accuracy` for BIRD. It is BIRD's official execution accuracy: a prediction is correct when it returns the same set of rows as the reference, ignoring order and duplicates. The query timeout defaults to 30 seconds for BIRD, matching the official evaluator (5 seconds for Spider). On the development Mac, 2 of the 1,534 reference queries exceed 30 seconds; they are reported as reference errors and left out of the denominator, whereas BIRD's own script would count them as wrong for every model. The Spider test-suite evaluator does not apply to BIRD, and `src.cost_comparison` reports BIRD's set-based accuracy automatically for BIRD results.

## Experimental discipline

- Use validation for development; reserve a final held-out test set if you later add one.
- Record the model, dataset revision, random seed, training subset, and hyperparameters for each run.
- Compare the fine-tuned checkpoint to the same model before fine-tuning and to a larger prompted model where API/model access permits.
- Avoid using the validation split to tune repeatedly and then reporting it as an unbiased test score.

## Folder structure

```text
text2sql-small-model/
├── configs/
│   └── baseline.json
├── data/
│   └── raw/                  # tables.json goes here; dataset fetched by HF Datasets
├── outputs/                  # checkpoints (gitignored)
├── results/                  # evaluation JSON (gitignored)
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── inspect_data.py
│   ├── inspect_schema.py
│   ├── download_spider_databases.py
│   ├── download_bird.py
│   ├── train.py
│   └── evaluate.py
├── .gitignore
├── requirements.txt
└── README.md
```
