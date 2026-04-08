#!/usr/bin/env python3
"""
Baseline anomaly detection with sklearn IsolationForest on stylometric features.

Training uses only genuine student (or human) writing. Test sensitivity by scoring
LLM-generated texts and comparing anomaly scores to the genuine baseline.

Notes
-----
- sklearn requires contamination in (0.0, 0.5], not 0. Use a tiny value (e.g. 1e-12)
  to approximate "no assumed contamination" in the training prior.
- Anomaly scores: ``score_samples`` returns values where **lower = more abnormal**
  (derived from average path length in isolation trees; see Liu et al., 2008).

Usage
-----
  Train (one .txt/.md/.pdf per document under corpus dir):
    python baseline_isolation_forest.py train --corpus-dir ./data/genuine \\
        --output ./models/if_baseline.joblib

  Sensitivity check (compare genuine holdout vs LLM folder):
    python baseline_isolation_forest.py evaluate --model ./models/if_baseline.joblib \\
        --genuine-dir ./data/genuine_holdout --llm-dir ./data/llm_synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ml_pipeline_prototype import (
    FEATURE_NAMES,
    extract_text_from_pdf,
    feature_vector_from_text,
    load_nlp,
)


def _read_document(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        return extract_text_from_pdf(path)
    return path.read_text(encoding="utf-8", errors="replace")


def iter_corpus_files(root: Path) -> list[Path]:
    """Collect .txt, .md, .pdf under root (non-recursive)."""
    exts = {".txt", ".md", ".pdf"}
    files: list[Path] = []
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return files


def iter_corpus_files_recursive(root: Path) -> list[Path]:
    exts = {".txt", ".md", ".pdf"}
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return files


def build_matrix(
    paths: list[Path],
    nlp,
) -> tuple[np.ndarray, list[str]]:
    rows: list[np.ndarray] = []
    ids: list[str] = []
    for p in paths:
        try:
            text = _read_document(p)
        except OSError as e:
            print(f"Skip (read error) {p}: {e}", file=sys.stderr)
            continue
        if not text.strip():
            print(f"Skip (empty) {p}", file=sys.stderr)
            continue
        try:
            v = feature_vector_from_text(text, nlp)
        except Exception as e:
            print(f"Skip (features) {p}: {e}", file=sys.stderr)
            continue
        rows.append(v)
        ids.append(str(p))
    if not rows:
        raise SystemExit("No usable documents: check corpus directory and file contents.")
    return np.vstack(rows), ids


def cmd_train(args: argparse.Namespace) -> None:
    root = Path(args.corpus_dir)
    if not root.is_dir():
        sys.exit(f"Not a directory: {root}")

    paths = (
        iter_corpus_files_recursive(root)
        if args.recursive
        else iter_corpus_files(root)
    )
    nlp = load_nlp(args.model)
    X, doc_ids = build_matrix(paths, nlp)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # sklearn rejects contamination=0; use smallest positive float in (0, 0.5].
    contamination = float(args.contamination)
    if contamination <= 0.0 or contamination > 0.5:
        sys.exit("contamination must be in (0, 0.5]; use a small value like 1e-12.")

    clf = IsolationForest(
        n_estimators=args.n_estimators,
        contamination=contamination,
        max_samples=args.max_samples,
        random_state=args.random_state,
        n_jobs=-1,
        verbose=0,
    )
    clf.fit(Xs)

    bundle: dict[str, Any] = {
        "isolation_forest": clf,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES,
        "contamination": contamination,
        "spacy_model": args.model,
        "n_training_docs": len(doc_ids),
        "training_paths": doc_ids,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    print(f"Saved model bundle to {out}")
    print(f"Trained on {len(doc_ids)} documents, {X.shape[1]} features.")


def score_documents(
    bundle: dict[str, Any],
    paths: list[Path],
    nlp,
) -> list[dict[str, Any]]:
    """Return per-file scores. Lower score_samples => more anomalous."""
    clf: IsolationForest = bundle["isolation_forest"]
    scaler: StandardScaler = bundle["scaler"]
    rows: list[dict[str, Any]] = []
    for p in paths:
        text = _read_document(p)
        if not text.strip():
            continue
        x = feature_vector_from_text(text, nlp).reshape(1, -1)
        x = scaler.transform(x)
        # score_samples: higher => more inlier-like; lower => more outlier-like
        ss = clf.score_samples(x)[0]
        df = clf.decision_function(x)[0]
        pred = clf.predict(x)[0]
        rows.append(
            {
                "path": str(p),
                "score_samples": float(ss),
                "decision_function": float(df),
                "predicted_label": int(pred),
                "label_name": "inlier" if pred == 1 else "outlier",
            }
        )
    return rows


def cmd_evaluate(args: argparse.Namespace) -> None:
    bundle = joblib.load(args.model)
    nlp = load_nlp(bundle.get("spacy_model", "en_core_web_sm"))

    g_root = Path(args.genuine_dir)
    l_root = Path(args.llm_dir)
    g_paths = iter_corpus_files_recursive(g_root) if args.recursive else iter_corpus_files(g_root)
    l_paths = iter_corpus_files_recursive(l_root) if args.recursive else iter_corpus_files(l_root)

    genuine_scores = score_documents(bundle, g_paths, nlp)
    llm_scores = score_documents(bundle, l_paths, nlp)

    def summarize(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
        if not rows:
            return {"name": name, "n": 0, "mean_score_samples": None}
        ss = np.array([r["score_samples"] for r in rows], dtype=np.float64)
        return {
            "name": name,
            "n": len(rows),
            "mean_score_samples": float(ss.mean()),
            "std_score_samples": float(ss.std(ddof=0)),
            "min_score_samples": float(ss.min()),
            "max_score_samples": float(ss.max()),
        }

    report = {
        "genuine": summarize(genuine_scores, "genuine_holdout"),
        "llm": summarize(llm_scores, "llm_injected"),
        "per_file_genuine": genuine_scores,
        "per_file_llm": llm_scores,
        "interpretation": (
            "score_samples: higher = closer to genuine baseline; "
            "lower = more anomalous (shorter average path in isolation trees)."
        ),
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("--- Summary (score_samples: higher ≈ more like training genuine) ---")
        for key in ("genuine", "llm"):
            s = report[key]
            print(f"\n{s['name']}: n={s['n']}")
            if s["n"]:
                print(
                    f"  mean={s['mean_score_samples']:.6f}  "
                    f"std={s['std_score_samples']:.6f}  "
                    f"range=[{s['min_score_samples']:.6f}, {s['max_score_samples']:.6f}]"
                )
        print("\n" + report["interpretation"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolation Forest baseline for document stylometry")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Fit on genuine corpus")
    p_train.add_argument("--corpus-dir", type=Path, required=True)
    p_train.add_argument("--output", type=Path, required=True, help="joblib path for bundle")
    p_train.add_argument("--model", default="en_core_web_sm")
    p_train.add_argument(
        "--contamination",
        type=float,
        default=1e-12,
        help="Must be in (0, 0.5]; sklearn does not allow 0 (default: 1e-12)",
    )
    p_train.add_argument("--n-estimators", type=int, default=300, dest="n_estimators")
    p_train.add_argument(
        "--max-samples",
        type=str,
        default="auto",
        help='float in (0,1] or "auto"',
    )
    p_train.add_argument("--random-state", type=int, default=42, dest="random_state")
    p_train.add_argument(
        "--recursive",
        action="store_true",
        help="Include subdirectories when collecting corpus files",
    )
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Compare genuine vs LLM folders")
    p_eval.add_argument("--model", type=Path, required=True)
    p_eval.add_argument("--genuine-dir", type=Path, required=True)
    p_eval.add_argument("--llm-dir", type=Path, required=True)
    p_eval.add_argument("--json", action="store_true")
    p_eval.add_argument("--recursive", action="store_true")
    p_eval.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    if args.command == "train":
        ms = args.max_samples
        if ms != "auto":
            args.max_samples = float(ms)
    args.func(args)


if __name__ == "__main__":
    main()
