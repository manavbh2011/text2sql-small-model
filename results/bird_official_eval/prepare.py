import json, sys, os
dev = json.load(open(sys.argv[1])); out = sys.argv[3]
os.makedirs(out, exist_ok=True)
ex = json.load(open(sys.argv[2]))["examples"]
assert [e["question"] for e in ex] == [r["question"] for r in dev], "order mismatch"
with open(f"{out}/dev_gold.sql", "w") as f:
    for r in dev: f.write(f"{r['SQL']}\t{r['db_id']}\n")
json.dump({str(i): f"{(e['prediction'] or ' ')}\t----- bird -----\t{r['db_id']}" for i, (e, r) in enumerate(zip(ex, dev))},
          open(f"{out}/predict_dev.json", "w"))
