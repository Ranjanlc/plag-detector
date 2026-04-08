#!/usr/bin/env python3
"""
Fetch LLM-generated essays from Hugging Face datasets library.
Loads artfultom/llm-generated-essays and saves to .jsonl for downstream processing.

Usage:
    python fetch_llm_essays.py --output ./data/llm_essays.jsonl --max-rows 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch LLM essays from Hugging Face datasets")
    parser.add_argument(
        "--dataset",
        default="artfultom/llm-generated-essays",
        help="HF dataset identifier",
    )
    parser.add_argument(
        "--config",
        default="one prompt",
        help="Dataset config name",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split (train/test/validation)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./data/llm_essays.jsonl"),
        help="Output .jsonl file",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Stop after N rows (0 = fetch all)",
    )

    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset {args.dataset} [{args.split}] with config '{args.config}' ...")
    ds = load_dataset(args.dataset, name=args.config, split=args.split)
    
    if args.max_rows and args.max_rows > 0:
        n = min(args.max_rows, len(ds))
        ds = ds.select(range(n))
        print(f"Using capped subset: {n} rows")
    
    print(f"Loaded {len(ds)} rows, saving to {args.output} ...\n")

    # Save to JSONL
    row_count = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds, start=1):
            f.write(json.dumps(row) + "\n")
            row_count += 1
            if i % 2000 == 0:
                print(f"Saved {i}/{len(ds)} rows")

    print(f"\nSuccessfully saved {row_count} rows to {args.output}")
    
    # Print sample
    print("\nSample row:")
    first_row = ds[0]
    for key in ["title", "prompt", "text", "model"]:
        if key in first_row:
            val = first_row[key]
            if len(str(val)) > 100:
                print(f"  {key}: {str(val)[:100]}...")
            else:
                print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
