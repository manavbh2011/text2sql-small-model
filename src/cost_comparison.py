"""Compare fine-tuned small-model token cost against Claude token and dollar cost."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from src.compare_models import parse_official_scores
from src.data import TABLES_PATHS, format_input, load_benchmark, load_schema_map


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def official_tsa(log: Path | None) -> float | None:
    return parse_official_scores(log.read_text(encoding="utf-8"))[0] if log else None


def execution_accuracy(examples: list[dict], benchmark: str) -> float | None:
    """Spider: project multiset match. BIRD: official set-based EX."""
    scored = [e for e in examples if e.get("execution_status") not in (None, "reference_error")]
    if not scored:
        return None
    if benchmark == "bird":
        return sum(e["set_execution_match"] for e in scored) / len(scored)
    return sum(e["execution_status"] == "match" for e in scored) / len(scored)


def small_summary(results: dict, n: int) -> dict:
    examples = results["examples"][:n]
    run = results.get("training_run") or {}
    schema_format = results.get("schema_format") or run.get("schema_format") or "compact"
    benchmark = results.get("benchmark", "spider")
    schemas = load_schema_map(TABLES_PATHS[benchmark], schema_format)
    tokenizer = AutoTokenizer.from_pretrained(results["model"])
    input_tokens = [
        len(tokenizer(format_input(e["question"], e["db_id"], schemas, schema_format, e.get("evidence"))).input_ids)
        for e in examples
    ]
    output_tokens = [len(tokenizer(e["prediction"]).input_ids) for e in examples]

    training_tokens = None
    if run:
        train = load_benchmark(benchmark)["train"]
        max_in, max_out = run["max_input_length"], run["max_target_length"]
        per_example = sum(
            min(len(tokenizer(format_input(r["question"], r["db_id"], schemas, schema_format, r.get("evidence"))).input_ids), max_in)
            + min(len(tokenizer(text_target=r["query"]).input_ids), max_out)
            for r in train
        ) / len(train)
        training_tokens = per_example * run["training_examples"] * run["train_metrics"]["epoch"]

    return {
        "system": results["model"],
        "mean_input_tokens": sum(input_tokens) / n,
        "mean_output_tokens": sum(output_tokens) / n,
        "one_time_training_tokens": training_tokens,
        "mean_seconds_per_query": results["mean_generation_seconds_per_example"],
        "execution_accuracy": execution_accuracy(examples, benchmark),
    }


def llm_summary(results: dict, queries_per_month: int) -> dict:
    return {
        "system": f"{results['model']} (effort={results['effort']})",
        "mean_input_tokens": results["mean_input_tokens"],
        "mean_output_tokens": results["mean_output_tokens"],
        "cost_per_query_usd": results["cost_per_query_usd"],
        "batch_cost_per_query_usd": results["batch_api_cost_per_query_usd"],
        "monthly_cost_usd": results["cost_per_query_usd"] * queries_per_month,
        "mean_seconds_per_query": results["mean_generation_seconds_per_example"],
        "execution_accuracy": execution_accuracy(
            results["examples"], results.get("benchmark", "spider")
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-results", type=Path, required=True)
    parser.add_argument("--llm-results", type=Path, nargs="+", required=True)
    parser.add_argument("--small-official-log", type=Path)
    parser.add_argument(
        "--llm-official-logs", type=Path, nargs="*", default=[],
        help="Official evaluator logs aligned with --llm-results",
    )
    parser.add_argument("--queries-per-month", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("results/cost_comparison.json"))
    args = parser.parse_args()
    if args.llm_official_logs and len(args.llm_official_logs) != len(args.llm_results):
        parser.error("--llm-official-logs must align one-to-one with --llm-results")

    small = load(args.small_results)
    llms = [load(path) for path in args.llm_results]
    n = len(llms[0]["examples"])
    if any(len(r["examples"]) != n for r in llms):
        parser.error("all LLM runs must cover the same number of examples")
    small_questions = [(e["question"], e["db_id"]) for e in small["examples"][:n]]
    for r in llms:
        if [(e["question"], e["db_id"]) for e in r["examples"]] != small_questions:
            parser.error(f"{r['model']} examples are not the first {n} small-model examples")
    full_split = n == len(small["examples"])

    small_row = small_summary(small, n)
    small_row["official_test_suite_accuracy"] = official_tsa(args.small_official_log) if full_split else None
    llm_rows = []
    for index, r in enumerate(llms):
        row = llm_summary(r, args.queries_per_month)
        log = args.llm_official_logs[index] if args.llm_official_logs else None
        row["official_test_suite_accuracy"] = official_tsa(log) if full_split else None
        llm_rows.append(row)

    summary = {
        "n_examples": n,
        "queries_per_month": args.queries_per_month,
        "small_model": small_row,
        "llms": llm_rows,
        "note": "Token counts use each model's own tokenizer, so they are not directly comparable.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def fmt(value, spec):
        return "n/a" if value is None else format(value, spec)

    print(f"{n} examples; monthly cost at {args.queries_per_month:,} queries")
    print("| System | In tok/query | Out tok/query | Training tokens | $/1k queries | $/1k batch | $/month | s/query | Exec acc | TSA |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row in [small_row, *llm_rows]:
        print(
            f"| {row['system']} | {row['mean_input_tokens']:.0f} | {row['mean_output_tokens']:.0f} | "
            f"{fmt(row.get('one_time_training_tokens'), ',.0f')} | "
            f"{fmt(row.get('cost_per_query_usd') and row['cost_per_query_usd'] * 1000, '.4f')} | "
            f"{fmt(row.get('batch_cost_per_query_usd') and row['batch_cost_per_query_usd'] * 1000, '.4f')} | "
            f"{fmt(row.get('monthly_cost_usd'), '.2f')} | {row['mean_seconds_per_query']:.3f} | "
            f"{fmt(row['execution_accuracy'], '.3f')} | {fmt(row['official_test_suite_accuracy'], '.3f')} |"
        )
    print(summary["note"])
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
