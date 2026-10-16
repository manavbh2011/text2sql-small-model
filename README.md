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

2. Fine-tune on all 7,000 training examples for three epochs:

```bash
python -m src.train --model google-t5/t5-small
```

For a quick pipeline smoke test, use a subset instead:

```bash
python -m src.train --model google-t5/t5-small --max-train 1000 --epochs 1
```

Training saves all epoch checkpoints and restores the checkpoint with the lowest validation loss before writing the final model directory. `run_metadata.json` records the selected checkpoint and loss, training duration, device, model size, parameters, arguments, train metrics, and validation-loss history. To train on the complete shuffled training split, omit `--max-train` (or set it to `7000`); `--max-train 0` selects zero rows and is rejected. For the full-data comparison while monitoring the first 200 validation rows:

```bash
python -m src.train --model google-t5/t5-small --max-eval 200 --epochs 3 \
  --output-dir outputs/t5-small-spider-full-7k-e3
```

Training writes `run_metadata.json` in the output directory with the training duration, device, model size, parameters, arguments, train metrics, and validation-loss history.

To resume an interrupted run, pass its latest completed checkpoint and keep the original output directory and training arguments:

```bash
python -m src.train --model google-t5/t5-small --max-eval 200 --epochs 3 \
  --output-dir outputs/t5-small-spider-full-7k-e3 \
  --resume-from-checkpoint outputs/t5-small-spider-full-7k-e3/checkpoint-1750
```

Check input-length truncation before a schema experiment:

```bash
python -m src.inspect_schema --model google-t5/t5-small --max-input-length 512
```

For a controlled structured-schema experiment, keep model, data split, seed, input length, and optimization settings fixed; change only the schema format and use a new output directory:

```bash
python -m src.train --model google-t5/t5-small --max-eval 200 --epochs 3 \
  --schema-format structured \
  --output-dir outputs/t5-small-spider-structured-7k-e3
```

Evaluate it using the same format:

```bash
python -m src.evaluate --model outputs/t5-small-spider-structured-7k-e3 \
  --split validation --limit 0 --schema-format structured \
  --database-dir data/raw/spider/database \
  --output results/structured_7k_e3_execution.json
```

To test a lower learning rate with early stopping, retain the compact schema and use a separate output directory:

```bash
python -m src.train --model google-t5/t5-small --max-eval 200 --epochs 5 \
  --learning-rate 1e-4 --early-stopping-patience 1 \
  --output-dir outputs/t5-small-spider-lr1e-4-early-stop
```

3. Compare the base and fine-tuned models on the same complete validation split:

```bash
python -m src.evaluate --model google-t5/t5-small --split validation --limit 0 \
  --output results/baseline_full.json
python -m src.evaluate --model outputs/t5-small-spider-instruct --split validation --limit 0 \
  --output results/finetuned_full.json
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
│   ├── train.py
│   └── evaluate.py
├── .gitignore
├── requirements.txt
└── README.md
```
