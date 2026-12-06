"""Concatenate finished shard vote outputs into one vote output.

Usage: merge_votes.py <output> <shard vote json>...  Each shard vote json (..._partNN.json) is
paired with its candidates shard (train_n8_partNN.jsonl) to record every example's question
index as "row_index", so the merged file may skip shards that are not finished.
"""
import json
import os
import re
import sys

out, parts = sys.argv[1], sys.argv[2:]
examples, used = [], []
for part in parts:
    try:
        with open(part, encoding="utf-8") as f:
            shard = json.load(f)["examples"]
    except (OSError, ValueError) as exc:
        print(f"skipping {part}: {exc}")
        continue
    number = re.search(r"part(\d+)\.json$", part).group(1)
    candidates = os.path.join(os.path.dirname(part), f"train_n8_part{number}.jsonl")
    with open(candidates, encoding="utf-8") as f:
        indices = [json.loads(line)["index"] for line in f]
    if len(indices) != len(shard):
        print(f"skipping {part}: {len(shard)} examples but {len(indices)} candidates")
        continue
    for example, index in zip(shard, indices):
        example["row_index"] = index
    examples += shard
    used.append(part)
valid = [e for e in examples if e.get("execution_status") != "reference_error"]
summary = {
    "shards": used,
    "questions": len(examples),
    "oracle_accuracy": sum(bool(e.get("oracle")) for e in valid) / len(valid),
    "greedy_accuracy": sum(bool(e.get("greedy_correct")) for e in valid) / len(valid),
    "set_execution_accuracy": sum(bool(e.get("set_execution_match")) for e in valid) / len(valid),
}
with open(out, "w", encoding="utf-8") as f:
    json.dump({**summary, "examples": examples}, f)
print(json.dumps(summary))
