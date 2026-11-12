"""Supervised fine-tuning with Hugging Face Trainer for causal LMs (Qwen) or T5."""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
import numpy as np
import torch
from datasets import Dataset, concatenate_datasets
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    DataCollatorForSeq2Seq, EarlyStoppingCallback, Trainer, TrainingArguments,
    set_seed,
)
from src.data import (
    BENCHMARKS, SCHEMA_FORMATS, TABLES_PATHS, load_benchmark, load_model, load_schema_map,
    row_to_pair,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="spider")
    parser.add_argument("--output-dir", default="outputs/qwen3.5-0.8b-spider")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-eval", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--lora-rank", type=int, default=0, help="0 trains all weights")
    parser.add_argument(
        "--schema-format", choices=SCHEMA_FORMATS, default="compact"
    )
    parser.add_argument(
        "--extra-train", nargs=2, metavar=("ROWS_JSON", "TABLES_JSON"),
        help="extra training rows (db_id, question, evidence, query, difficulty) and their schemas",
    )
    parser.add_argument(
        "--cot-train", metavar="ROWS_JSON",
        help="train on step-by-step answers: these rows (BIRD format plus cot) replace the "
             "benchmark train split; --extra-train rows then also need a cot field",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--max-target-length", type=int, default=256)
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    raw = load_benchmark(args.benchmark)
    schema_map = load_schema_map(TABLES_PATHS[args.benchmark], args.schema_format)
    train_rows = raw["train"]
    if args.cot_train:
        with open(args.cot_train, encoding="utf-8") as f:
            train_rows = Dataset.from_list([
                {"db_id": r["db_id"], "question": r["question"], "evidence": r.get("evidence", ""),
                 "query": r["SQL"], "difficulty": r.get("difficulty", ""), "cot": r["cot"]}
                for r in json.load(f)
            ])
    if args.extra_train:
        rows_path, tables_path = args.extra_train
        with open(rows_path, encoding="utf-8") as f:
            extra_rows = Dataset.from_list(json.load(f)).cast(train_rows.features)
        train_rows = concatenate_datasets([train_rows, extra_rows])
        schema_map = {**load_schema_map(tables_path, args.schema_format), **schema_map}
    train_rows = train_rows.shuffle(seed=args.seed)
    val_rows = raw["validation"]
    if args.max_train is not None:
        train_rows = train_rows.select(range(min(args.max_train, len(train_rows))))
    if args.max_eval is not None:
        val_rows = val_rows.select(range(min(args.max_eval, len(val_rows))))
    if len(train_rows) == 0:
        parser.error("training set is empty")
    if len(val_rows) == 0:
        parser.error("evaluation set is empty")
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience cannot be negative")
    print(f"Training examples: {len(train_rows)}; evaluation examples: {len(val_rows)}")

    tokenizer, model, decoder_only = load_model(args.model)
    if args.lora_rank:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=2 * args.lora_rank,
            target_modules="all-linear",
            task_type="CAUSAL_LM" if decoder_only else "SEQ_2_SEQ_LM",
        ))
        model.print_trainable_parameters()
    trainable_parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def target(row):
        return row["cot"] if args.cot_train else row["query"]

    prompts = [row_to_pair(row, schema_map, args.schema_format)[0] for row in train_rows]
    answers = [" " + target(row) for row in train_rows]
    keep = [
        index for index, (prompt_ids, answer_ids) in enumerate(zip(
            tokenizer(prompts)["input_ids"], tokenizer(answers)["input_ids"]
        ))
        if len(prompt_ids) <= args.max_input_length and len(answer_ids) < args.max_target_length
    ]
    dropped_long_examples = len(train_rows) - len(keep)
    train_rows = train_rows.select(keep)
    print(f"Dropped {dropped_long_examples} training examples with a prompt over "
          f"{args.max_input_length} or an answer over {args.max_target_length} tokens")
    if len(train_rows) == 0:
        parser.error("every training example exceeds --max-input-length")

    def tokenize_rows(rows, use_target=target):
        inputs, targets = [], []
        for row in rows:
            inputs.append(row_to_pair(row, schema_map, args.schema_format)[0])
            targets.append(use_target(row))
        encoded = tokenizer(inputs, max_length=args.max_input_length,
                            truncation=True)
        if not decoder_only:
            labels = tokenizer(text_target=targets,
                               max_length=args.max_target_length, truncation=True)
            encoded["labels"] = labels["input_ids"]
            return Dataset.from_dict(encoded)
        # Loss covers only the SQL and EOS, not the prompt.
        answers = tokenizer([" " + t for t in targets],
                            max_length=args.max_target_length, truncation=True)
        input_ids, labels = [], []
        for prompt, answer in zip(encoded["input_ids"], answers["input_ids"]):
            answer = answer + [tokenizer.eos_token_id]
            input_ids.append(prompt + answer)
            labels.append([-100] * len(prompt) + answer)
        return Dataset.from_dict({
            "input_ids": input_ids,
            "attention_mask": [[1] * len(ids) for ids in input_ids],
            "labels": labels,
        })

    train_ds = tokenize_rows(train_rows)
    eval_ds = None if args.cot_train else tokenize_rows(val_rows, lambda row: row["query"])
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=25,
        save_strategy="epoch",
        eval_strategy="no" if args.cot_train else "epoch",
        save_total_limit=3,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available() and not decoder_only,
        report_to="none",
        seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    callbacks = (
        [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
        if args.early_stopping_patience
        else []
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    started = time.perf_counter()
    train_result = trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint
    )
    training_seconds = time.perf_counter() - started
    best_checkpoint = trainer.state.best_model_checkpoint
    adapter_dir = os.path.join(args.output_dir, "adapter")
    if args.lora_rank:
        if best_checkpoint:
            trainer.model = PeftModel.from_pretrained(load_model(args.model)[1], best_checkpoint)
        trainer.model.save_pretrained(adapter_dir)
        trainer.model = trainer.model.merge_and_unload()
    elif best_checkpoint:
        # Trainer's built-in best-model reload mismatches Qwen3.5 checkpoint key names.
        _, trainer.model, _ = load_model(best_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    model_size_bytes = sum(
        os.path.getsize(os.path.join(args.output_dir, filename))
        for filename in os.listdir(args.output_dir)
        if filename.endswith((".safetensors", ".bin"))
    )
    run_metadata = {
        "model": args.model,
        "benchmark": args.benchmark,
        "extra_train": args.extra_train,
        "cot_train": args.cot_train,
        "output_dir": args.output_dir,
        "training_examples": len(train_rows),
        "dropped_long_training_examples": dropped_long_examples,
        "evaluation_examples": len(val_rows),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "early_stopping_patience": args.early_stopping_patience,
        "lora_rank": args.lora_rank,
        "schema_format": args.schema_format,
        "seed": args.seed,
        "max_input_length": args.max_input_length,
        "max_target_length": args.max_target_length,
        "training_seconds": training_seconds,
        "train_metrics": train_result.metrics,
        "evaluation_history": [
            record for record in trainer.state.log_history if "eval_loss" in record
        ],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": trainable_parameter_count,
        "saved_model_size_bytes": model_size_bytes,
        "adapter_size_bytes": sum(
            os.path.getsize(os.path.join(adapter_dir, f)) for f in os.listdir(adapter_dir)
        ) if args.lora_rank else None,
        "device": device,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "best_global_step": trainer.state.best_global_step,
    }
    with open(os.path.join(args.output_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)
    print(f"Saved model to {args.output_dir}")


if __name__ == "__main__":
    main()
