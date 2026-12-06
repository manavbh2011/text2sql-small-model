"""Concatenate shard vote outputs (in shard order) into one vote output with its examples."""
import json
import sys

out, parts = sys.argv[1], sys.argv[2:]
examples = []
for part in parts:
    with open(part, encoding="utf-8") as f:
        examples += json.load(f)["examples"]
valid = [e for e in examples if e.get("execution_status") != "reference_error"]
summary = {
    "shards": parts,
    "questions": len(examples),
    "oracle_accuracy": sum(bool(e.get("oracle")) for e in valid) / len(valid),
    "greedy_accuracy": sum(bool(e.get("greedy_correct")) for e in valid) / len(valid),
    "set_execution_accuracy": sum(bool(e.get("set_execution_match")) for e in valid) / len(valid),
}
with open(out, "w", encoding="utf-8") as f:
    json.dump({**summary, "examples": examples}, f)
print(json.dumps(summary))
