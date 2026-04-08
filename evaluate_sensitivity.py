#!/usr/bin/env python3
"""
Evaluate AI detection sensitivity: score LLM essays and compute FPR/TPR at multiple thresholds.

Usage:
  python evaluate_sensitivity.py \\
    --model ./models/if_ivypanda.joblib \\
    --llm-essays ./data/llm_essays.jsonl \\
    --holdout-report ./models/if_ivypanda_holdout_report.json \\
    --output ./models/sensitivity_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from datasets import load_dataset

from ml_pipeline_prototype import feature_vector_from_doc, load_nlp


def score_texts(
    texts: list[str],
    bundle: dict[str, Any],
    nlp,
    n_process: int,
    batch_size: int,
    progress_every: int,
    label: str,
) -> np.ndarray:
    """Batch-score texts with the trained IF model; lower means more anomalous."""
    clf = bundle["isolation_forest"]
    scaler = bundle["scaler"]

    scores: list[float] = []
    docs = nlp.pipe(texts, n_process=n_process, batch_size=batch_size)
    total = len(texts)
    for i, doc in enumerate(docs, start=1):
        try:
            x = feature_vector_from_doc(doc, len(texts[i - 1])).reshape(1, -1)
            x_scaled = scaler.transform(x)
            ss = float(clf.score_samples(x_scaled)[0])
            scores.append(ss)
        except Exception as e:
            print(f"Warning: skip {label} essay {i}: {e}", file=sys.stderr)
            continue

        if progress_every > 0 and i % progress_every == 0:
            print(f"  Scored {i}/{total} {label} essays", flush=True)

    return np.array(scores, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate AI detection sensitivity on LLM essays"
    )
    parser.add_argument("--model", type=Path, required=True, help="Trained model joblib")
    parser.add_argument(
        "--llm-essays",
        type=Path,
        required=True,
        help=".jsonl file with LLM essays (expects 'text' field)",
    )
    parser.add_argument(
        "--holdout-report",
        type=Path,
        required=True,
        help="Holdout report JSON from training",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./models/sensitivity_report.json"),
        help="Output report JSON",
    )
    parser.add_argument(
        "--max-llm-rows",
        type=int,
        default=0,
        help="Limit LLM essays for quick test (0 = all)",
    )
    parser.add_argument(
        "--n-process",
        type=int,
        default=1,
        help="spaCy workers",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="spaCy batch size",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Progress print interval while scoring.",
    )
    parser.add_argument(
        "--max-genuine-rows",
        type=int,
        default=0,
        help="Optional cap for genuine holdout rows (0 = full holdout).",
    )

    args = parser.parse_args()

    # Load model and NLP
    print(f"Loading model from {args.model} ...", flush=True)
    bundle = joblib.load(args.model)
    nlp = load_nlp(bundle.get("spacy_model", "en_core_web_sm"))
    if "ner" in nlp.pipe_names:
        nlp.disable_pipe("ner")

    # Load holdout report
    print(f"Loading holdout report from {args.holdout_report} ...", flush=True)
    holdout_report = json.loads(args.holdout_report.read_text())
    genuine_summary = holdout_report["holdout_summary"]

    # Rebuild genuine holdout split from HF dataset metadata so FPR is exact.
    dataset_name = holdout_report.get("dataset", bundle.get("dataset"))
    dataset_split = holdout_report.get("split", bundle.get("dataset_split", "train"))
    train_fraction = float(holdout_report.get("train_fraction", bundle.get("train_fraction", 0.9)))
    seed = int(holdout_report.get("seed", bundle.get("seed", 42)))
    text_column = "TEXT"

    print(
        f"Loading genuine dataset {dataset_name} [{dataset_split}] to rebuild holdout ...",
        flush=True,
    )
    ds = load_dataset(dataset_name, split=dataset_split)
    split_ds = ds.train_test_split(
        test_size=(1.0 - train_fraction),
        seed=seed,
        shuffle=True,
    )
    holdout_ds = split_ds["test"]
    genuine_texts = [str(t) for t in holdout_ds[text_column] if str(t).strip()]
    if args.max_genuine_rows and args.max_genuine_rows > 0:
        genuine_texts = genuine_texts[: args.max_genuine_rows]
    print(f"Loaded {len(genuine_texts)} genuine holdout essays", flush=True)

    # Load and score LLM essays
    print(f"Loading LLM essays from {args.llm_essays} ...", flush=True)
    llm_essays: list[str] = []
    with open(args.llm_essays, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            try:
                row = json.loads(line)
                text = row.get("text", "").strip()
                if text:
                    llm_essays.append(text)
                    if args.max_llm_rows and len(llm_essays) >= args.max_llm_rows:
                        break
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(llm_essays)} LLM essays")
    if not llm_essays:
        sys.exit("No LLM essays loaded.")

    print(f"Scoring {len(genuine_texts)} genuine holdout essays ...", flush=True)
    genuine_scores = score_texts(
        genuine_texts,
        bundle,
        nlp,
        n_process=args.n_process,
        batch_size=args.batch_size,
        progress_every=args.progress_every,
        label="genuine",
    )
    print(f"Successfully scored {len(genuine_scores)} genuine holdout essays")

    print(f"Scoring {len(llm_essays)} LLM essays ...", flush=True)
    llm_scores = score_texts(
        llm_essays,
        bundle,
        nlp,
        n_process=args.n_process,
        batch_size=args.batch_size,
        progress_every=args.progress_every,
        label="LLM",
    )
    print(f"Successfully scored {len(llm_scores)} LLM essays")

    if genuine_scores.size == 0:
        sys.exit("No genuine holdout essays were successfully scored.")
    if llm_scores.size == 0:
        sys.exit("No LLM essays were successfully scored.")

    # Compute thresholds from scored genuine distribution
    thresholds = {
        "p01": float(np.percentile(genuine_scores, 1)),
        "p05": float(np.percentile(genuine_scores, 5)),
        "p10": float(np.percentile(genuine_scores, 10)),
        "p20": float(np.percentile(genuine_scores, 20)),
        "mean": float(genuine_scores.mean()),
    }

    # Compute FPR/TPR at each threshold
    results: dict[str, Any] = {
        "n_genuine_holdout": int(genuine_scores.size),
        "n_llm_scored": len(llm_scores),
        "genuine_mean": float(genuine_scores.mean()),
        "genuine_std": float(genuine_scores.std(ddof=0)),
        "llm_mean": float(llm_scores.mean()),
        "llm_std": float(llm_scores.std(ddof=0)),
        "llm_min": float(llm_scores.min()),
        "llm_max": float(llm_scores.max()),
        "operating_points": {},
    }

    for name, threshold in thresholds.items():
        # FPR = genuine below threshold / all genuine
        fp = int((genuine_scores < threshold).sum())
        fpr = float(fp) / len(genuine_scores) if genuine_scores.size else 0.0

        # TPR = LLM below threshold / all LLM
        tp = (llm_scores < threshold).sum()
        tpr = float(tp) / len(llm_scores) if llm_scores.size else 0.0

        results["operating_points"][name] = {
            "threshold": float(threshold),
            "fpr": fpr,
            "tpr": tpr,
            "n_genuine_flagged": fp,
            "n_llm_flagged": int(tp),
        }

    # Save report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved sensitivity report to {args.output}")

    # Print summary
    print("\n" + "=" * 70)
    print("SENSITIVITY EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Genuine holdout: n={results['n_genuine_holdout']}, "
          f"mean={results['genuine_mean']:.4f}±{results['genuine_std']:.4f}")
    print(f"LLM essays: n={results['n_llm_scored']}, "
          f"mean={results['llm_mean']:.4f}±{results['llm_std']:.4f}")
    print("\n" + "Threshold".ljust(12) + "FPR".ljust(10) + "TPR".ljust(10) + "Notes")
    print("-" * 70)
    for name in ["p05", "p10", "p20", "mean"]:
        if name in results["operating_points"]:
            op = results["operating_points"][name]
            fpr = op["fpr"]
            tpr = op["tpr"]
            thresh = op["threshold"]
            note = ""
            if name == "p05":
                note = "(5% FP on genuine)"
            elif name == "mean":
                note = "(avg genuine score)"
            print(f"{name:12} {fpr:6.2%}      {tpr:6.2%}     {note}")
            print(f"             (threshold={thresh:.4f})")
    print("=" * 70)


if __name__ == "__main__":
    main()
