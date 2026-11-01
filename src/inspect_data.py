"""Print sample rows and report schema coverage."""
import argparse
from src.data import load_schema_map, load_benchmark, row_to_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args()

    data = load_benchmark()
    schema_map = load_schema_map()
    print(f"Dataset splits: { {name: len(split) for name, split in data.items()} }")
    print(f"Schemas loaded: {len(schema_map)}")
    train = data["train"]
    if len(train):
        coverage = sum(1 for row in train if row["db_id"] in schema_map) / len(train)
        print(f"Training examples with schema: {coverage:.1%}")
    for row in train.select(range(min(args.n, len(train)))):
        model_input, target = row_to_pair(row, schema_map)
        print("\n" + "=" * 80)
        print("DB:", row["db_id"])
        print("INPUT:", model_input[:1500])
        print("TARGET SQL:", target)


if __name__ == "__main__":
    main()
