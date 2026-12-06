"""Generate several SQL candidates per BIRD question, then pick one by executing and voting.

Two subcommands:

  generate  Write candidates for each question to a JSONL file: one greedy answer
            (the same call as src.evaluate) plus N-1 sampled answers.
  vote      Optionally repair each candidate, execute them, group candidates that return
            the same set of rows, and pick a group: the largest one, with an optional
            rule that prefers a non-empty result. Scores the picks like src.evaluate.

Settings are fixed in advance (16 candidates, temperature 0.8, top-p 0.95) and are not
tuned on BIRD dev.

Examples:
    python -m src.sample_vote generate --model outputs/bird-values-synsql30k \
        --backend vllm --output results/candidates/dev_n16.jsonl
    python -m src.sample_vote vote --candidates results/candidates/dev_n16.jsonl \
        --output results/bird_vote16_repair_nonempty_validation.json
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.data import (
    DATABASE_DIRS, EXECUTION_TIMEOUTS, TABLES_PATHS, load_benchmark, load_schema_map,
    load_schema_records, row_to_pair,
)

DEFAULTS = {"num_candidates": 16, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 256}


def first_line(text: str) -> str:
    # BIRD SQL is always one line; models keep writing past it.
    return text.strip().split("\n")[0]


def build_prompts(schema_format: str, limit: int | None, split: str = "validation"):
    rows = list(load_benchmark("bird")[split])
    if limit:
        rows = rows[:limit]
    schemas = load_schema_map(TABLES_PATHS["bird"], schema_format)
    return rows, [row_to_pair(row, schemas, schema_format)[0] for row in rows]


def generate_hf(args, prompts):
    import torch
    from src.data import load_model

    tokenizer, model, decoder_only = load_model(args.model)
    if not decoder_only:
        raise SystemExit("sampling is implemented for decoder-only models")
    tokenizer.padding_side = "left"
    model.to("cuda").eval()
    sampled = args.num_candidates - 1
    outputs, seconds = [], []
    for start in range(0, len(prompts), args.batch_size):
        batch = prompts[start:start + args.batch_size]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=args.max_input_length).to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            # Same call as src.evaluate, so the greedy candidate reproduces its predictions.
            greedy = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id,
                                    eos_token_id=tokenizer.eos_token_id)
            samples = model.generate(
                **encoded, max_new_tokens=args.max_new_tokens, do_sample=True,
                temperature=args.temperature, top_p=args.top_p, top_k=0, repetition_penalty=1.0,
                num_return_sequences=sampled, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            ) if sampled else None
        torch.cuda.synchronize()
        seconds.extend([(time.perf_counter() - t0) / len(batch)] * len(batch))
        width = encoded["input_ids"].shape[1]
        greedy_text = tokenizer.batch_decode(greedy[:, width:], skip_special_tokens=True)
        sample_text = (tokenizer.batch_decode(samples[:, width:], skip_special_tokens=True)
                       if sampled else [])
        for i, text in enumerate(greedy_text):
            others = sample_text[i * sampled:(i + 1) * sampled]
            outputs.append([first_line(text)] + [first_line(t) for t in others])
        print(f"generated {len(outputs)}/{len(prompts)}", flush=True)
    return outputs, seconds


def generate_vllm(args, prompts):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Keep the first max_input_length tokens, as the HF tokenizer's truncation does.
    token_prompts = [TokensPrompt(prompt_token_ids=tokenizer(p)["input_ids"][:args.max_input_length])
                     for p in prompts]
    options = dict(model=args.model, dtype="bfloat16",
                   max_model_len=args.max_input_length + args.max_new_tokens,
                   gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
                   generation_config="vllm", enable_prefix_caching=True)
    try:
        # Qwen3.5 checkpoints include a vision encoder; load only the language model.
        llm = LLM(**options, language_model_only=True)
    except TypeError:
        llm = LLM(**options)
    # No stop sequence: outputs may start with a newline, and first_line() strips before cutting,
    # exactly as src.evaluate does. Fine-tuned models end with EOS, so this costs little.
    greedy = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    sampled = SamplingParams(n=args.num_candidates - 1, temperature=args.temperature, top_p=args.top_p,
                             top_k=-1, repetition_penalty=1.0, max_tokens=args.max_new_tokens,
                             seed=args.seed)
    t0 = time.perf_counter()
    greedy_out = llm.generate(token_prompts, greedy)
    sample_out = llm.generate(token_prompts, sampled) if args.num_candidates > 1 else None
    per_question = (time.perf_counter() - t0) / len(prompts)
    outputs = []
    for i, g in enumerate(greedy_out):
        candidates = [first_line(g.outputs[0].text)]
        if sample_out:
            candidates += [first_line(o.text) for o in sample_out[i].outputs]
        outputs.append(candidates)
    return outputs, [per_question] * len(prompts)


def cmd_generate(args):
    rows, prompts = build_prompts(args.schema_format, args.limit, args.split)
    backend = generate_vllm if args.backend == "vllm" else generate_hf
    outputs, seconds = backend(args, prompts)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for index, (row, candidates, secs) in enumerate(zip(rows, outputs, seconds)):
            f.write(json.dumps({"index": index, "db_id": row["db_id"], "question": row["question"],
                                "candidates": candidates, "generation_seconds": secs}) + "\n")
    settings = {k: getattr(args, k) for k in
                ("model", "backend", "num_candidates", "temperature", "top_p", "max_new_tokens",
                 "max_input_length", "schema_format", "seed", "split")}
    with open(args.output + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({**settings, "questions": len(rows),
                   "mean_generation_seconds_per_question": sum(seconds) / len(seconds)}, f, indent=2)
    print(f"wrote {len(rows)} questions to {args.output}")


# ---------------------------------------------------------------- voting

def _execute(database: Path, sql: str, timeout: float):
    from src.execution import run_read_only_query

    try:
        return run_read_only_query(database, sql, timeout), None
    except (sqlite3.Error, ValueError) as exc:
        return None, str(exc)


def _empty(rows) -> bool:
    return not rows or all(all(value is None for value in row) for row in rows)


def vote_one(job):
    """Execute, group and pick for one question. Returns a dict of the outcome."""
    candidates, record, database, gold_sql, timeout, repair, nonempty = job
    from src.sql_repair import Schema, repair_sql

    schema = Schema.from_record(record) if repair else None
    cache: dict[str, tuple] = {}
    groups: dict[frozenset, list[int]] = {}
    group_rows: dict[frozenset, tuple] = {}
    signatures: dict[int, frozenset] = {}
    final_sql = []
    repairs = 0
    for index, sql in enumerate(candidates):
        key = " ".join(sql.split())
        if key not in cache:
            if not key:
                cache[key] = (sql, None, "empty")
            elif repair:
                result = repair_sql(sql, schema, database, timeout)
                repairs += bool(result.repairs)
                cache[key] = (result.sql, result.rows, result.error)
            else:
                cache[key] = (sql, *_execute(database, sql, timeout))
        fixed, rows, error = cache[key]
        final_sql.append(fixed)
        if rows is not None:
            signature = frozenset(rows)
            groups.setdefault(signature, []).append(index)
            group_rows[signature] = rows
            signatures[index] = signature

    gold_rows, gold_error = _execute(database, gold_sql, timeout)
    gold = frozenset(gold_rows) if gold_rows is not None else None

    votes = 0
    if not groups:
        pick, reason = 0, "all candidates failed; greedy"
    else:
        # Largest group; ties go to the group holding the earliest candidate (index 0 is greedy).
        ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
        signature, members = ordered[0]
        reason = "majority"
        if nonempty and _empty(group_rows[signature]):
            filled = [kv for kv in ordered if not _empty(group_rows[kv[0]])]
            if filled:
                signature, members = filled[0]
                reason = "non-empty rule"
        pick, votes = members[0], len(members)
    return {
        "prediction": final_sql[pick],
        "pick_index": pick,
        "pick_reason": reason,
        "num_groups": len(groups),
        "num_failed": len(candidates) - sum(len(v) for v in groups.values()),
        "votes": votes,
        "candidates_repaired": repairs,
        "oracle": gold is not None and gold in groups,
        "greedy_correct": gold is not None and signatures.get(0) == gold,
        # One entry per result group, for verifier training and analysis.
        "groups": [
            {"sql": final_sql[members[0]], "members": members, "votes": len(members),
             "num_rows": len(group_rows[signature]), "preview": _preview(group_rows[signature]),
             "empty": _empty(group_rows[signature]),
             "correct": gold is not None and signature == gold}
            for signature, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
        ],
    }


def _cell(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value)
    return text if len(text) <= 40 else text[:40] + "..."


def _preview(rows, limit: int = 5) -> list[list[str]]:
    return [[_cell(v) for v in row] for row in rows[:limit]]


def cmd_vote(args):
    from src.evaluate import score_predictions
    from src.execution import find_database

    with open(args.candidates, encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    split_rows = load_benchmark("bird")[args.split]
    # Look rows up by each item's index, so a shard of a candidates file works too.
    rows = [split_rows[item["index"]] for item in items]
    if [r["question"] for r in rows] != [i["question"] for i in items]:
        raise SystemExit("candidate file does not match the BIRD question order")
    records = load_schema_records(TABLES_PATHS["bird"])
    database_dir = args.database_dir or DATABASE_DIRS["bird"]
    databases = {db: find_database(database_dir, db) for db in {r["db_id"] for r in rows}}
    timeout = EXECUTION_TIMEOUTS["bird"]
    jobs = [(item["candidates"][:args.num_candidates], records[row["db_id"]], databases[row["db_id"]],
             row["query"], timeout, not args.no_repair, not args.no_nonempty)
            for item, row in zip(items, rows)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        outcomes = list(pool.map(vote_one, jobs, chunksize=4))
    vote_seconds = time.perf_counter() - t0

    metrics, examples = score_predictions(rows, [o["prediction"] for o in outcomes], databases, timeout)
    for example, outcome, item in zip(examples, outcomes, items):
        example.update({k: v for k, v in outcome.items() if k != "prediction"})
        example["candidates"] = item["candidates"][:args.num_candidates]
    meta_path = args.candidates + ".meta.json"
    generation = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    valid = [o for o, e in zip(outcomes, examples) if e.get("execution_status") != "reference_error"]
    summary = {
        "candidates_file": args.candidates,
        "generation": generation,
        "num_candidates": args.num_candidates,
        "repair": not args.no_repair,
        "nonempty_rule": not args.no_nonempty,
        "oracle_accuracy": sum(o["oracle"] for o in valid) / len(valid),
        "greedy_accuracy": sum(o["greedy_correct"] for o in valid) / len(valid),
        "pick_reasons": dict(Counter(o["pick_reason"] for o in outcomes)),
        "mean_groups_per_question": sum(o["num_groups"] for o in outcomes) / len(outcomes),
        "vote_wall_seconds": vote_seconds,
        **metrics,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({**summary, "examples": examples}, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "generation"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True, help="merged model directory")
    gen.add_argument("--backend", choices=("hf", "vllm"), default="vllm")
    gen.add_argument("--output", required=True)
    gen.add_argument("--schema-format", default="values")
    gen.add_argument("--num-candidates", type=int, default=DEFAULTS["num_candidates"])
    gen.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    gen.add_argument("--top-p", type=float, default=DEFAULTS["top_p"])
    gen.add_argument("--max-new-tokens", type=int, default=DEFAULTS["max_new_tokens"])
    gen.add_argument("--max-input-length", type=int, default=4096)
    gen.add_argument("--batch-size", type=int, default=4, help="hf backend only")
    gen.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--limit", type=int, default=None)
    gen.add_argument("--split", choices=("train", "validation"), default="validation")
    gen.set_defaults(func=cmd_generate)

    vote = sub.add_parser("vote")
    vote.add_argument("--candidates", required=True)
    vote.add_argument("--output", required=True)
    vote.add_argument("--num-candidates", type=int, default=DEFAULTS["num_candidates"],
                      help="use only the first N candidates (greedy is first)")
    vote.add_argument("--no-repair", action="store_true")
    vote.add_argument("--no-nonempty", action="store_true")
    vote.add_argument("--workers", type=int, default=8)
    vote.add_argument("--split", choices=("train", "validation"), default="validation")
    vote.add_argument("--database-dir", default=None, help="defaults to the BIRD dev databases")
    vote.set_defaults(func=cmd_vote)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
