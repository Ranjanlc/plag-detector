#!/usr/bin/env python3
"""
Train Isolation Forest directly from Hugging Face IvyPanda essays.

Default behavior:
- Download `qwedsacf/ivypanda-essays` train split.
- Deterministic 90/10 split into train/holdout.
- Train on train subset (genuine-only unsupervised baseline).
- Evaluate score distribution on holdout genuine essays.
- Save model bundle + holdout metrics.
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
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ml_pipeline_prototype import FEATURE_NAMES, feature_vector_from_doc, load_nlp


def build_feature_matrix_from_texts(
    texts: list[str],
    nlp,
    n_process: int = 1,
    batch_size: int = 64,
    progress_every: int = 500,
) -> np.ndarray:
    rows: list[np.ndarray] = []
    valid_pairs = [(i, t) for i, t in enumerate(texts, start=1) if t and t.strip()]
    total = len(valid_pairs)
    if total == 0:
        raise SystemExit("No usable essays after feature extraction.")

    indices = [i for i, _ in valid_pairs]
    valid_texts = [t for _, t in valid_pairs]
    docs = nlp.pipe(valid_texts, n_process=n_process, batch_size=batch_size)

    for seen, (idx, doc) in enumerate(zip(indices, docs), start=1):
        try:
            rows.append(feature_vector_from_doc(doc, len(valid_texts[seen - 1])))
        except Exception as e:
            print(f"Skip row {idx} due to feature error: {e}", file=sys.stderr)
            continue
        if progress_every > 0 and seen % progress_every == 0:
            print(f"Processed {seen}/{total} essays")
    if not rows:
        raise SystemExit("No usable essays after feature extraction.")
    return np.vstack(rows)


def summarize_scores(scores: np.ndarray) -> dict[str, float]:
    return {
        "n": int(scores.size),
        "mean_score_samples": float(scores.mean()),
        "std_score_samples": float(scores.std(ddof=0)),
        "min_score_samples": float(scores.min()),
        "max_score_samples": float(scores.max()),
        "p05_score_samples": float(np.percentile(scores, 5)),
        "p50_score_samples": float(np.percentile(scores, 50)),
        "p95_score_samples": float(np.percentile(scores, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IF baseline from IvyPanda HF dataset")
    parser.add_argument("--dataset", default="qwedsacf/ivypanda-essays")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-column", default="TEXT")
    parser.add_argument("--source-column", default="SOURCE")
    parser.add_argument("--train-fraction", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="en_core_web_sm")
    parser.add_argument("--contamination", type=float, default=1e-12)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-samples", default="auto", help='float in (0,1] or "auto"')
    parser.add_argument(
        "--n-process",
        type=int,
        default=1,
        help="spaCy worker processes for feature extraction (Windows: try 2-6).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="spaCy batch size for nlp.pipe.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Progress print interval for feature extraction.",
    )
    parser.add_argument("--output-model", type=Path, default=Path("./models/if_ivypanda.joblib"))
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("./models/if_ivypanda_holdout_report.json"),
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional cap for quick experiments; 0 means use full dataset.",
    )
    args = parser.parse_args()

    if args.train_fraction <= 0 or args.train_fraction >= 1:
        sys.exit("--train-fraction must be in (0, 1).")
    if args.contamination <= 0 or args.contamination > 0.5:
        sys.exit("--contamination must be in (0, 0.5].")

    print(f"Downloading dataset {args.dataset} [{args.split}] ...")
    ds = load_dataset(args.dataset, split=args.split)
    if args.max_rows and args.max_rows > 0:
        n = min(args.max_rows, len(ds))
        ds = ds.select(range(n))
        print(f"Using capped subset: {n} rows")

    if args.text_column not in ds.column_names:
        sys.exit(f"Text column {args.text_column!r} not found. Columns: {ds.column_names}")

    print(f"Rows available: {len(ds)}")
    split_ds = ds.train_test_split(
        test_size=(1.0 - args.train_fraction),
        seed=args.seed,
        shuffle=True,
    )
    train_ds = split_ds["train"]
    holdout_ds = split_ds["test"]
    print(f"Train rows: {len(train_ds)} | Holdout rows: {len(holdout_ds)}")

    nlp = load_nlp(args.model)
    if "ner" in nlp.pipe_names:
        nlp.disable_pipe("ner")
    train_texts = [str(t) for t in train_ds[args.text_column]]
    holdout_texts = [str(t) for t in holdout_ds[args.text_column]]

    print("Extracting train features ...")
    X_train = build_feature_matrix_from_texts(
        train_texts,
        nlp,
        n_process=args.n_process,
        batch_size=args.batch_size,
        progress_every=args.progress_every,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    max_samples: str | float
    if args.max_samples == "auto":
        max_samples = "auto"
    else:
        max_samples = float(args.max_samples)

    clf = IsolationForest(
        n_estimators=args.n_estimators,
        contamination=float(args.contamination),
        max_samples=max_samples,
        random_state=args.seed,
        n_jobs=-1,
        verbose=0,
    )
    print("Training IsolationForest ...")
    clf.fit(X_train_scaled)

    print("Extracting holdout features ...")
    X_holdout = build_feature_matrix_from_texts(
        holdout_texts,
        nlp,
        n_process=args.n_process,
        batch_size=args.batch_size,
        progress_every=args.progress_every,
    )
    X_holdout_scaled = scaler.transform(X_holdout)
    holdout_scores = clf.score_samples(X_holdout_scaled)
    holdout_summary = summarize_scores(holdout_scores)

    # Persist only source links for traceability (avoid storing full essay text in model bundle).
    train_sources = (
        [str(s) for s in train_ds[args.source_column]]
        if args.source_column in train_ds.column_names
        else []
    )
    holdout_sources = (
        [str(s) for s in holdout_ds[args.source_column]]
        if args.source_column in holdout_ds.column_names
        else []
    )

    bundle: dict[str, Any] = {
        "isolation_forest": clf,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES,
        "contamination": float(args.contamination),
        "spacy_model": args.model,
        "dataset": args.dataset,
        "dataset_split": args.split,
        "train_fraction": float(args.train_fraction),
        "seed": int(args.seed),
        "n_training_docs": int(X_train.shape[0]),
        "n_holdout_docs": int(X_holdout.shape[0]),
        "train_sources": train_sources,
        "holdout_sources": holdout_sources,
        "holdout_summary": holdout_summary,
    }

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output_model)
    args.output_report.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": args.split,
                "train_fraction": args.train_fraction,
                "seed": args.seed,
                "n_training_docs": int(X_train.shape[0]),
                "n_holdout_docs": int(X_holdout.shape[0]),
                "holdout_summary": holdout_summary,
                "interpretation": (
                    "score_samples: higher = more inlier-like; lower = more anomalous."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved model: {args.output_model}")
    print(f"Saved holdout report: {args.output_report}")
    print("Holdout score summary:")
    for k, v in holdout_summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
