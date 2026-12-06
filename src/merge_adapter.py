"""Merge a LoRA adapter into its base model and save a full model directory.

src.evaluate and vLLM load the merged directory like any other checkpoint.

Example:
    python -m src.merge_adapter --adapter outputs/bird-values-synsql30k-adapter \
        --output outputs/bird-values-synsql30k
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from peft import PeftModel

from src.data import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base", default=None, help="defaults to the adapter's base model")
    args = parser.parse_args()

    with open(os.path.join(args.adapter, "adapter_config.json"), encoding="utf-8") as f:
        base = args.base or json.load(f)["base_model_name_or_path"]
    tokenizer, model, _ = load_model(base)
    merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    merged.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metadata = os.path.join(args.adapter, "run_metadata.json")
    if os.path.exists(metadata):
        shutil.copy(metadata, args.output)  # src.evaluate records it as training_run
    print(f"merged {args.adapter} into {base}; saved to {args.output}")


if __name__ == "__main__":
    main()
