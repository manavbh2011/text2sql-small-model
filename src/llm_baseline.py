"""Generate Spider SQL with a Claude model and record billed tokens and dollar cost."""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
from tqdm import tqdm

from src.data import (
    BENCHMARKS, SCHEMA_FORMATS, EXECUTION_TIMEOUTS, TABLES_PATHS, load_benchmark, load_schema_map,
    row_to_pair,
)
from src.evaluate import score_predictions
from src.execution import find_database

# USD per million tokens (input, output), Anthropic first-party list prices as of 2026-10.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-1": (10.00, 50.00),
}

SYSTEM_PROMPT = (
    "You translate English questions into SQLite queries for the given database "
    "schema. Reply with exactly one SQLite query and nothing else: no explanation, "
    "no markdown, no trailing commentary."
)


def clean_sql(text: str) -> str:
    """Strip markdown fences and collapse the query onto one line."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    return re.sub(r"\s+", " ", text).strip().rstrip(";").strip()


def request_cost(usage: dict, model: str) -> float:
    input_price, output_price = PRICES[model]
    # Cache writes bill at 1.25x input and cache reads at 0.1x input.
    input_tokens = (
        usage["input_tokens"]
        + 1.25 * usage["cache_creation_input_tokens"]
        + 0.1 * usage["cache_read_input_tokens"]
    )
    return (input_tokens * input_price + usage["output_tokens"] * output_price) / 1e6


def generate(client, model: str, effort: str, prompt: str) -> dict:
    started = time.perf_counter()
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    seconds = time.perf_counter() - started
    text = "".join(block.text for block in response.content if block.type == "text")
    usage = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "cache_creation_input_tokens": response.usage.cache_creation_input_tokens or 0,
        "cache_read_input_tokens": response.usage.cache_read_input_tokens or 0,
    }
    return {
        "raw_text": text,
        "stop_reason": response.stop_reason,
        "served_model": response.model,
        "usage": usage,
        "seconds": seconds,
        "request_id": response._request_id,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICES))
    parser.add_argument(
        "--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"]
    )
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="spider")
    parser.add_argument("--split", default="validation", choices=["train", "validation"])
    parser.add_argument(
        "--limit", type=int, default=20,
        help="Number of examples; 0 runs the full split (paid API calls)",
    )
    parser.add_argument(
        "--schema-format", choices=SCHEMA_FORMATS, default="compact"
    )
    parser.add_argument("--database-dir", default=None)
    parser.add_argument(
        "--execution-timeout", type=float, default=None,
        help="Seconds per query; defaults to 5 for Spider and 30 for BIRD",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.execution_timeout is None:
        args.execution_timeout = EXECUTION_TIMEOUTS[args.benchmark]

    data = load_benchmark(args.benchmark)[args.split]
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    rows = list(data)
    schemas = load_schema_map(TABLES_PATHS[args.benchmark], args.schema_format)
    databases = (
        {db_id: find_database(args.database_dir, db_id) for db_id in set(data["db_id"])}
        if args.database_dir else None
    )

    prefix = "" if args.benchmark == "spider" else f"{args.benchmark}_"
    suffix = "" if args.schema_format == "compact" else f"_{args.schema_format}"
    output = Path(
        args.output
        or f"results/{prefix}{args.model}_{args.effort}_{args.split}{suffix}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # Each response is appended as it arrives so a rerun resumes instead of paying again.
    cache_path = output.with_suffix(".responses.jsonl")
    cached = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            cached[record["index"]] = record

    prompts = [row_to_pair(row, schemas, args.schema_format)[0] for row in rows]
    pending = [i for i in range(len(rows)) if i not in cached]
    print(f"{len(rows)} examples; {len(cached)} cached; {len(pending)} to request")
    if pending:
        client = anthropic.Anthropic()
        with cache_path.open("a", encoding="utf-8") as cache_file, \
                ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(generate, client, args.model, args.effort, prompts[i]): i
                for i in pending
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Claude"):
                record = {"index": futures[future], **future.result()}
                cache_file.write(json.dumps(record) + "\n")
                cache_file.flush()
                cached[record["index"]] = record

    responses = [cached[i] for i in range(len(rows))]
    predictions = [clean_sql(r["raw_text"]) for r in responses]
    metrics, examples = score_predictions(
        rows, predictions, databases, args.execution_timeout
    )
    for example, response in zip(examples, responses):
        price_model = response["served_model"] if response["served_model"] in PRICES else args.model
        example.update({
            "raw_response": response["raw_text"],
            "stop_reason": response["stop_reason"],
            "served_model": response["served_model"],
            "usage": response["usage"],
            "cost_usd": request_cost(response["usage"], price_model),
            "seconds": response["seconds"],
            "request_id": response["request_id"],
        })

    n = len(examples)
    total_cost = sum(e["cost_usd"] for e in examples)
    results = {
        "model": args.model,
        "effort": args.effort,
        "benchmark": args.benchmark,
        "split": args.split,
        "n_examples": n,
        "schema_format": args.schema_format,
        "system_prompt": SYSTEM_PROMPT,
        "price_per_million_tokens": dict(zip(("input", "output"), PRICES[args.model])),
        **metrics,
        "total_input_tokens": sum(e["usage"]["input_tokens"] for e in examples),
        "total_output_tokens": sum(e["usage"]["output_tokens"] for e in examples),
        "mean_input_tokens": sum(e["usage"]["input_tokens"] for e in examples) / max(1, n),
        "mean_output_tokens": sum(e["usage"]["output_tokens"] for e in examples) / max(1, n),
        "total_cost_usd": total_cost,
        "cost_per_query_usd": total_cost / max(1, n),
        "batch_api_cost_per_query_usd": total_cost / max(1, n) / 2,
        "mean_generation_seconds_per_example": sum(e["seconds"] for e in examples) / max(1, n),
        "refusals": sum(e["stop_reason"] == "refusal" for e in examples),
        "fallback_served": sum(e["served_model"] != args.model for e in examples),
        "database_dir": args.database_dir,
        "note": (
            "Output tokens include billed thinking tokens. Batch API cost assumes the "
            "50% batch discount; latency is wall-clock per request with concurrent workers."
        ),
        "examples": examples,
    }
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "examples"}, indent=2))
    print(f"Detailed results written to {output}")


if __name__ == "__main__":
    main()
