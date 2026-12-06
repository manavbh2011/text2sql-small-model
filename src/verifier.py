"""A learned verifier that picks among result groups of sampled SQL candidates.

For each group of candidates that return the same rows, the verifier sees the question,
schema, one SQL of the group and a preview of its result, and answers " yes" or " no".
Its score, logit(yes) - logit(no), plus weight * log(votes) picks the group.

Subcommands (all read vote outputs from src.sample_vote, which record the groups):

  data    Build yes/no examples from a train-split vote output; about 10% of training
          databases are held out for choosing the vote weight.
  train   LoRA-train the verifier on top of the generator, with a wall-clock limit.
  score   Score every group of a vote output; writes the scores next to it.
  select  Pick a group per question from scored outputs; chooses the vote weight on the
          held-out train databases, then reports BIRD dev accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

from src.data import TABLES_PATHS, load_benchmark, load_schema_map, row_to_pair

ANSWERS = (" yes", " no")
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def held_out(db_id: str) -> bool:
    """About 10% of databases, chosen by a stable hash."""
    return int(hashlib.md5(db_id.encode()).hexdigest(), 16) % 10 == 0


def verifier_prompt(row, schemas, schema_format: str, group: dict) -> str:
    prompt = row_to_pair(row, schemas, schema_format)[0]  # ends with "SQL:"
    rows = "; ".join("(" + ", ".join(r) + ")" for r in group["preview"]) or "no rows"
    return (f"{prompt} {group['sql']}\n"
            f"Result: {group['num_rows']} rows. First rows: {rows}\n"
            "Does this SQL correctly answer the question? Answer:")


def _rows(vote, split):
    """The question row of each vote example (merged shard outputs carry "row_index")."""
    rows = load_benchmark("bird")[split]
    return [rows[example.get("row_index", i)] for i, example in enumerate(vote["examples"])]


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_data(args):
    vote = _load(args.vote)
    rows = _rows(vote, "train")
    schemas = load_schema_map(TABLES_PATHS["bird"], args.schema_format)
    train, held = [], []
    for row, example in zip(rows, vote["examples"]):
        if example.get("execution_status") == "reference_error" or not example.get("groups"):
            continue
        # Only questions where candidates disagree: that is the only case the verifier scores, and
        # it keeps the yes-rate close to dev's (26% vs 21%; over all train groups it is 40% vs 26%,
        # because the generator was trained on these questions).
        if len(example["groups"]) < 2 and not args.all_questions:
            continue
        for group in example["groups"][:args.max_groups]:
            item = {"prompt": verifier_prompt(row, schemas, args.schema_format, group),
                    "label": bool(group["correct"]), "db_id": row["db_id"]}
            (held if held_out(row["db_id"]) else train).append(item)
    for name, items in (("train", train), ("heldout", held)):
        with open(f"{args.output}.{name}.jsonl", "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        yes = sum(i["label"] for i in items)
        print(f"{name}: {len(items)} examples, {yes} yes ({yes / max(1, len(items)):.0%})")


def _answer_ids(tokenizer):
    ids = [tokenizer(a, add_special_tokens=False)["input_ids"] for a in ANSWERS]
    if any(len(i) != 1 for i in ids):
        raise SystemExit(f"answers are not single tokens: {ids}")
    return ids[0][0], ids[1][0]


def cmd_train(args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)

    from src.data import load_model

    set_seed(args.seed)
    tokenizer, model, _ = load_model(args.model)
    yes_id, no_id = _answer_ids(tokenizer)
    with open(args.data, encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    input_ids, labels, dropped = [], [], 0
    for item in items:
        ids = tokenizer(item["prompt"])["input_ids"]
        if len(ids) + 1 > args.max_length:
            dropped += 1
            continue
        answer = yes_id if item["label"] else no_id
        input_ids.append(ids + [answer])
        labels.append([-100] * len(ids) + [answer])
    print(f"training examples: {len(input_ids)} (dropped {dropped} longer than {args.max_length})")
    dataset = Dataset.from_dict({"input_ids": input_ids, "labels": labels,
                                 "attention_mask": [[1] * len(i) for i in input_ids]}).shuffle(seed=args.seed)

    model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    deadline = time.time() + args.max_minutes * 60

    class StopAtDeadline(TrainerCallback):
        def on_step_end(self, _args, state, control, **_):
            if time.time() > deadline:
                print(f"time limit reached at step {state.global_step}; stopping", flush=True)
                control.should_training_stop = True
            return control

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output, learning_rate=args.learning_rate, num_train_epochs=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            lr_scheduler_type="linear", warmup_steps=20, logging_steps=25, save_strategy="no",
            report_to="none", seed=args.seed, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}),
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
        callbacks=[StopAtDeadline()],
    )
    started = time.time()
    result = trainer.train()
    model.save_pretrained(os.path.join(args.output, "adapter"))
    merged = model.merge_and_unload()
    merged.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    with open(os.path.join(args.output, "verifier_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"base": args.model, "data": args.data, "examples": len(input_ids),
                   "steps": trainer.state.global_step, "seconds": time.time() - started,
                   "train_loss": result.training_loss, **{k: getattr(args, k) for k in (
                       "learning_rate", "batch_size", "gradient_accumulation_steps", "lora_rank",
                       "max_length", "max_minutes")}}, f, indent=2)
    print("VERIFIER_SAVED", args.output)


def cmd_score(args):
    import torch

    from src.data import load_model

    tokenizer, model, _ = load_model(args.model)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"  # keep the candidate SQL and question at the end
    model.to("cuda").eval()
    yes_id, no_id = _answer_ids(tokenizer)
    vote = _load(args.vote)
    rows = _rows(vote, args.split)
    schemas = load_schema_map(TABLES_PATHS["bird"], args.schema_format)
    jobs = []  # (example index, group index, prompt)
    for i, (row, example) in enumerate(zip(rows, vote["examples"])):
        if args.split == "train" and not held_out(row["db_id"]):
            continue
        groups = example.get("groups") or []
        if len(groups) < 2:
            continue  # nothing to choose
        for g, group in enumerate(groups):
            jobs.append((i, g, verifier_prompt(row, schemas, args.schema_format, group)))
    print(f"scoring {len(jobs)} groups", flush=True)
    scores = {}
    started = time.time()
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start:start + args.batch_size]
        encoded = tokenizer([p for _, _, p in batch], return_tensors="pt", padding=True,
                            truncation=True, max_length=args.max_length).to("cuda")
        with torch.no_grad():
            # Only the last position is needed; full logits over a 248k vocabulary are huge.
            logits = model(**encoded, logits_to_keep=1).logits[:, -1, :].float()
        for (i, g, _), value in zip(batch, (logits[:, yes_id] - logits[:, no_id]).tolist()):
            scores.setdefault(str(i), {})[str(g)] = value
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"vote": args.vote, "split": args.split, "seconds": time.time() - started,
                   "groups_scored": len(jobs), "scores": scores}, f)
    print(f"scored {len(jobs)} groups in {time.time() - started:.0f}s")


def pick(groups, scores: dict, weight: float, nonempty: bool):
    """Index of the chosen group: best verifier score + weight * log(votes)."""
    def value(g):
        return scores.get(str(g), 0.0) + weight * math.log(groups[g]["votes"])
    order = sorted(range(len(groups)), key=lambda g: (-value(g), groups[g]["members"][0]))
    choice = order[0]
    if nonempty and groups[choice]["empty"]:
        choice = next((g for g in order if not groups[g]["empty"]), choice)
    return choice


def accuracy(vote, scores, weight, nonempty, keep=None):
    correct = total = 0
    for i, example in enumerate(vote["examples"]):
        if keep is not None and not keep(i):
            continue
        if example.get("execution_status") == "reference_error":
            continue
        total += 1
        groups = example.get("groups") or []
        if not groups:
            continue
        correct += groups[pick(groups, scores.get(str(i), {}), weight, nonempty)]["correct"]
    return correct / max(1, total), total


def cmd_select(args):
    table, plain = None, None
    if args.weight is not None:
        weight = args.weight  # e.g. 0.5, the weight chosen on held-out training databases
    else:
        if not (args.train_vote and args.train_scores):
            raise SystemExit("give --weight, or --train-vote and --train-scores to choose it")
        train_vote, train_scores = _load(args.train_vote), _load(args.train_scores)["scores"]
        rows = _rows(train_vote, "train")
        keep = lambda i: held_out(rows[i]["db_id"])  # noqa: E731
        table = {w: accuracy(train_vote, train_scores, w, True, keep)[0] for w in WEIGHTS}
        plain = accuracy(train_vote, {}, 1.0, True, keep)[0]
        weight = max(WEIGHTS, key=lambda w: (table[w], -w))
        print(f"held-out train databases: vote+non-empty {plain:.4f}; verifier by weight " +
              ", ".join(f"{w}: {a:.4f}" for w, a in table.items()) + f" -> weight {weight}")

    dev_vote, dev_scores = _load(args.dev_vote), _load(args.dev_scores)["scores"]
    predictions = []
    for i, example in enumerate(dev_vote["examples"]):
        groups = example.get("groups") or []
        if groups:
            predictions.append(groups[pick(groups, dev_scores.get(str(i), {}), weight, True)]["sql"])
        else:
            predictions.append(example["prediction"])
    from src.data import DATABASE_DIRS, EXECUTION_TIMEOUTS
    from src.evaluate import score_predictions
    from src.execution import find_database
    rows = list(load_benchmark("bird")["validation"])
    databases = {db: find_database(DATABASE_DIRS["bird"], db) for db in {r["db_id"] for r in rows}}
    metrics, examples = score_predictions(rows, predictions, databases, EXECUTION_TIMEOUTS["bird"])
    summary = {"weight": weight, "heldout_train_accuracy_by_weight": table,
               "heldout_train_vote_nonempty_accuracy": plain, **metrics}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({**summary, "examples": examples}, f, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data")
    d.add_argument("--vote", required=True, help="train-split vote output")
    d.add_argument("--output", required=True, help="prefix for .train.jsonl and .heldout.jsonl")
    d.add_argument("--schema-format", default="values")
    d.add_argument("--max-groups", type=int, default=4)
    d.add_argument("--all-questions", action="store_true", help="also use questions with one result group")
    d.set_defaults(func=cmd_data)

    t = sub.add_parser("train")
    t.add_argument("--model", required=True, help="the merged generator")
    t.add_argument("--data", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--learning-rate", type=float, default=1e-4)
    t.add_argument("--batch-size", type=int, default=2)
    t.add_argument("--gradient-accumulation-steps", type=int, default=8)
    t.add_argument("--lora-rank", type=int, default=16)
    t.add_argument("--max-length", type=int, default=4608)
    t.add_argument("--max-minutes", type=float, default=120)
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=cmd_train)

    s = sub.add_parser("score")
    s.add_argument("--model", required=True, help="the merged verifier")
    s.add_argument("--vote", required=True)
    s.add_argument("--split", choices=("train", "validation"), required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--schema-format", default="values")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--max-length", type=int, default=4608)
    s.set_defaults(func=cmd_score)

    p = sub.add_parser("select")
    p.add_argument("--train-vote", help="train-split vote output, to choose the weight")
    p.add_argument("--train-scores", help="verifier scores on held-out train databases")
    p.add_argument("--weight", type=float, default=None,
                   help="use this weight instead of choosing it (the reported system used 0.5)")
    p.add_argument("--dev-vote", required=True)
    p.add_argument("--dev-scores", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_select)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
