"""Untuned baseline: an instruction-tuned Qwen answers each BIRD dev question once, greedily.

Fair comparison with the fine-tuned model: the same question, evidence and schema text (the
"values" format), the same databases and scoring. Only the wrapping differs, because untuned
chat models need it: a chat template with a short instruction, thinking off, and the SQL taken
from the reply's ```sql block (or from its first SELECT/WITH) with line breaks collapsed. No
repairs, constraints, voting or syntax fixing.

Example:
    python -m src.untuned_baseline --model Qwen/Qwen3.5-9B --output results/bird_untuned_qwen3.5-9b.json
"""
from __future__ import annotations

import argparse
import json
import re
import time

from src.data import (DATABASE_DIRS, EXECUTION_TIMEOUTS, TABLES_PATHS, load_benchmark,
                      load_schema_map, row_to_pair)

SYSTEM = ("You are an expert SQLite analyst. Given a database schema and a question, write one "
          "SQLite query that answers it. Reply with only the query in a ```sql code block.")


def user_message(prompt: str) -> str:
    # The fine-tuned model's prompt without its trailing "SQL:" completion cue.
    return prompt.rsplit("SQL:", 1)[0].rstrip()


def extract_sql(text: str) -> str:
    text = text.split("</think>")[-1]
    block = re.search(r"```(?:sqlite|sql)?\s*(.*?)```", text, re.S | re.I)
    if block:
        sql = block.group(1)
    else:
        start = re.search(r"\b(SELECT|WITH)\b", text, re.I)
        sql = text[start.start():] if start else text
    return " ".join(sql.split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=6144)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--dtype", default="bfloat16", help="float16 on GPUs without bf16 (Turing)")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true", help="skip CUDA graphs to save memory")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    rows = list(load_benchmark("bird")["validation"])[:args.limit]
    schemas = load_schema_map(TABLES_PATHS["bird"], "values")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts, truncated = [], 0
    for row in rows:
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_message(row_to_pair(row, schemas, "values")[0])}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        limit = args.max_model_len - args.max_new_tokens
        if len(ids) > limit:
            truncated += 1
            ids = ids[:limit]
        prompts.append(TokensPrompt(prompt_token_ids=ids))
    options = dict(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
                   gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True,
                   generation_config="vllm", tensor_parallel_size=args.tensor_parallel_size,
                   max_num_seqs=128,  # Qwen3.5 linear-attention cache limits concurrent sequences
                   enforce_eager=args.enforce_eager)
    try:
        llm = LLM(**options, language_model_only=True)
    except TypeError:
        llm = LLM(**options)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens))
    seconds = (time.perf_counter() - t0) / len(rows)
    replies = [o.outputs[0].text for o in outputs]
    predictions = [extract_sql(r) for r in replies]

    from src.evaluate import score_predictions
    from src.execution import find_database
    databases = {db: find_database(DATABASE_DIRS["bird"], db) for db in {r["db_id"] for r in rows}}
    metrics, examples = score_predictions(rows, predictions, databases, EXECUTION_TIMEOUTS["bird"])
    for example, reply in zip(examples, replies):
        example["raw_reply"] = reply
    summary = {"model": args.model, "harness": "chat template, thinking off, greedy, one answer; "
               "SQL taken from the ```sql block, no repairs", "truncated_prompts": truncated,
               "mean_generation_seconds_per_question": seconds,
               "replies_without_sql_block": sum("```" not in r for r in replies), **metrics}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({**summary, "examples": examples}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
