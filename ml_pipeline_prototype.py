#!/usr/bin/env python3
"""
Phase 1 ML pipeline prototype: PDF text extraction, spaCy NLP, stylometric features.

Features
--------
- PyMuPDF: extract plain text from PDFs.
- spaCy: tokenization, sentence segmentation, dependency parses.
- Syntactic tree depth: dependency-tree depth statistics per sentence and document.
- Burstiness: gap-based burstiness for content-word types (Fano-style score on inter-arrival gaps).
- lexicalrichness: MTLD and HD-D (HDD) on spaCy-aligned token text.

Usage
-----
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    python ml_pipeline_prototype.py path/to/doc.pdf
    python ml_pipeline_prototype.py path/to/doc.pdf --text-file sample.txt  # skip PDF, use text file

References
----------
- MTLD / HD-D: McCarthy & Jarvis; lexicalrichness package.
- Burstiness (gap variance / mean): Fano factor on gaps; common in stylometry for "clumpiness" of types.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import fitz  # PyMuPDF
import numpy as np
import spacy
from lexicalrichness import LexicalRichness


# ---------------------------------------------------------------------------
# 1. Extraction (PyMuPDF)
# ---------------------------------------------------------------------------


def extract_text_from_pdf(path: Path) -> str:
    """Extract UTF-8 text from a PDF using PyMuPDF."""
    doc = fitz.open(path)
    try:
        parts: list[str] = []
        for page in doc:
            parts.append(page.get_text("text"))
    finally:
        doc.close()
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. spaCy loading
# ---------------------------------------------------------------------------


def load_nlp(model: str = "en_core_web_sm") -> spacy.language.Language:
    try:
        return spacy.load(model)
    except OSError as e:
        raise SystemExit(
            f"spaCy model {model!r} not found. Install with:\n"
            f"  python -m spacy download {model}\n"
        ) from e


# ---------------------------------------------------------------------------
# 3. Syntactic tree depth (dependency parse)
# ---------------------------------------------------------------------------
#
# For each token t, depth(t) = number of hops along head links until the head is the token itself
# (the syntactic root). The sentence tree depth is max_t depth(t). Document-level stats aggregate
# across sentences (mean / std of per-sentence max depth; mean token depth).
#


def dependency_depth_to_root(token: spacy.tokens.Token) -> int:
    """Steps from token to its sentence root (root has depth 0)."""
    depth = 0
    t = token
    seen: set[int] = set()
    while t.head is not t:
        if t.i in seen:
            break  # guard malformed graphs
        seen.add(t.i)
        depth += 1
        t = t.head
        if depth > 200:
            break
    return depth


def sentence_syntactic_depths(sent: spacy.tokens.Span) -> dict[str, float]:
    """Per-sentence dependency depth: max depth (tree height) and mean token depth."""
    tokens = [t for t in sent if not t.is_space]
    if not tokens:
        return {"max_depth": 0.0, "mean_depth": 0.0, "n_tokens": 0}
    depths = [dependency_depth_to_root(t) for t in tokens]
    return {
        "max_depth": float(max(depths)),
        "mean_depth": float(sum(depths) / len(depths)),
        "n_tokens": float(len(tokens)),
    }


def document_syntactic_depth_profile(doc: spacy.tokens.Doc) -> dict[str, Any]:
    """Aggregate syntactic depth over all sentences."""
    max_depths: list[float] = []
    mean_depths: list[float] = []
    for sent in doc.sents:
        s = sentence_syntactic_depths(sent)
        if s["n_tokens"] > 0:
            max_depths.append(s["max_depth"])
            mean_depths.append(s["mean_depth"])
    if not max_depths:
        return {
            "mean_max_depth": 0.0,
            "std_max_depth": 0.0,
            "mean_mean_depth": 0.0,
            "sentences_with_tokens": 0,
        }
    md = np.array(max_depths, dtype=np.float64)
    mm = np.array(mean_depths, dtype=np.float64)
    return {
        "mean_max_depth": float(md.mean()),
        "std_max_depth": float(md.std(ddof=0)),
        "mean_mean_depth": float(mm.mean()),
        "sentences_with_tokens": int(len(max_depths)),
    }


# ---------------------------------------------------------------------------
# 4. Burstiness (gap-based, type-level Fano factor)
# ---------------------------------------------------------------------------
#
# For each word type w that appears k >= 2 times, let positions be the indices of its
# occurrences in the sequence of content tokens (e.g. lemmas, excluding punctuation/stop
# is optional — here we use alphabetic lemmas, lowercased).
#
# Gaps: g_i = pos_{i+1} - pos_i  for i = 1..k-1.
# Let mu = mean(g), sigma^2 = variance(g). Define burstiness:
#
#     B(w) = sigma^2 / mu   if mu > 0, else NaN (skipped)
#
# This is the Fano factor of the gap distribution: high values mean irregular spacing (bursts).
# Document burstiness is the unweighted mean of B(w) over types with k >= 2 and mu > 0.
#


def content_lemmas(doc: spacy.tokens.Doc) -> list[str]:
    """Lemma sequence for alphabetic tokens (lowercased), excluding space."""
    out: list[str] = []
    for t in doc:
        if t.is_alpha and not t.is_space:
            out.append(t.lemma_.lower())
    return out


def type_burstiness_scores(positions_by_type: dict[str, list[int]]) -> dict[str, float]:
    """B(w) = Var(gaps) / mean(gaps) for each type with >=2 occurrences."""
    scores: dict[str, float] = {}
    for w, pos in positions_by_type.items():
        if len(pos) < 2:
            continue
        pos_sorted = sorted(pos)
        gaps = np.asarray(np.diff(pos_sorted), dtype=np.float64)
        mu = float(gaps.mean())
        if mu <= 0:
            continue
        var = float(gaps.var(ddof=0))
        scores[w] = var / mu
    return scores


def build_lemma_positions(lemmas: Sequence[str]) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = {}
    for i, w in enumerate(lemmas):
        positions.setdefault(w, []).append(i)
    return positions


def document_burstiness(lemmas: Sequence[str]) -> dict[str, Any]:
    """Aggregate gap-based burstiness over lemma types."""
    if len(lemmas) < 2:
        return {
            "mean_burstiness": 0.0,
            "median_burstiness": 0.0,
            "n_types_scored": 0,
            "formula": "B(w) = Var(gap) / E[gap] for gaps between consecutive occurrences of w",
        }
    pos_map = build_lemma_positions(lemmas)
    scores = type_burstiness_scores(pos_map)
    if not scores:
        vals = np.array([], dtype=np.float64)
    else:
        vals = np.array(list(scores.values()), dtype=np.float64)
    return {
        "mean_burstiness": float(vals.mean()) if vals.size else 0.0,
        "median_burstiness": float(np.median(vals)) if vals.size else 0.0,
        "n_types_scored": int(vals.size),
        "formula": "B(w) = Var(gap) / E[gap] for gaps between consecutive occurrences of w",
    }


# ---------------------------------------------------------------------------
# 5. Lexical richness: MTLD, HD-D (HDD)
# ---------------------------------------------------------------------------


def lexical_richness_from_doc(doc: spacy.tokens.Doc) -> dict[str, float]:
    """
    MTLD and HD-D using spaCy tokens (alphabetic word text, lowercased).
    LexicalRichness expects a string; we join tokens for a stable word sequence.
    """
    words = [t.text.lower() for t in doc if t.is_alpha and not t.is_space]
    if not words:
        return {"mtld": 0.0, "hdd": 0.0}
    text = " ".join(words)
    lex = LexicalRichness(text)
    mtld = float(lex.mtld(threshold=0.72))
    # HD-D requires draws < word count (sample size); cap at 42 for comparability.
    n_w = len(words)
    draws = min(42, n_w - 1) if n_w > 1 else 0
    hdd = float(lex.hdd(draws=draws)) if draws >= 1 else 0.0
    return {"mtld": mtld, "hdd": hdd}


# ---------------------------------------------------------------------------
# 6. Feature vector for ML (Isolation Forest, etc.)
# ---------------------------------------------------------------------------

# Order is stable for model persistence / sklearn pipelines.
FEATURE_NAMES: tuple[str, ...] = (
    "mean_max_depth",
    "std_max_depth",
    "mean_mean_depth",
    "mean_burstiness",
    "median_burstiness",
    "log1p_n_types_burst",
    "mtld",
    "hdd",
    "log1p_n_tokens",
    "log1p_n_sentences",
    "log1p_char_count",
)


def feature_vector_from_doc(doc: spacy.tokens.Doc, char_count: int) -> np.ndarray:
    """
    Fixed-order numeric feature vector for one document (use with StandardScaler downstream).
    """
    lemmas = content_lemmas(doc)
    depth_profile = document_syntactic_depth_profile(doc)
    burst = document_burstiness(lemmas)
    lr = lexical_richness_from_doc(doc)
    n_tokens = len([t for t in doc if not t.is_space])
    n_sents = len(list(doc.sents))

    row = np.array(
        [
            depth_profile["mean_max_depth"],
            depth_profile["std_max_depth"],
            depth_profile["mean_mean_depth"],
            burst["mean_burstiness"],
            burst["median_burstiness"],
            np.log1p(burst["n_types_scored"]),
            lr["mtld"],
            lr["hdd"],
            np.log1p(n_tokens),
            np.log1p(n_sents),
            np.log1p(char_count),
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)


def feature_vector_from_text(text: str, nlp: spacy.language.Language) -> np.ndarray:
    """Parse text with spaCy and return the feature vector."""
    doc = nlp(text)
    return feature_vector_from_doc(doc, len(text))


# ---------------------------------------------------------------------------
# 7. End-to-end pipeline
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    source: str
    char_count: int
    syntactic_depth: dict[str, Any]
    burstiness: dict[str, Any]
    lexical_richness: dict[str, float]
    n_tokens: int
    n_sentences: int


def run_pipeline(text: str, nlp: spacy.language.Language) -> PipelineResult:
    doc = nlp(text)
    lemmas = content_lemmas(doc)
    depth_profile = document_syntactic_depth_profile(doc)
    burst = document_burstiness(lemmas)
    lr = lexical_richness_from_doc(doc)
    return PipelineResult(
        source="inline",
        char_count=len(text),
        syntactic_depth=depth_profile,
        burstiness=burst,
        lexical_richness=lr,
        n_tokens=len([t for t in doc if not t.is_space]),
        n_sentences=len(list(doc.sents)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ML pipeline prototype: PDF + spaCy + features")
    parser.add_argument("input", nargs="?", help="Path to PDF (if not using --text-file)")
    parser.add_argument(
        "--text-file",
        type=Path,
        help="Read plain text from file instead of PDF",
    )
    parser.add_argument(
        "--model",
        default="en_core_web_sm",
        help="spaCy model name (default: en_core_web_sm)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON only",
    )
    args = parser.parse_args()

    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8", errors="replace")
        source = str(args.text_file)
    elif args.input:
        path = Path(args.input)
        if not path.is_file():
            sys.exit(f"Not a file: {path}")
        text = extract_text_from_pdf(path)
        source = str(path)
    else:
        parser.error("Provide a PDF path or --text-file")

    nlp = load_nlp(args.model)
    result = run_pipeline(text, nlp)
    result.source = source
    out = asdict(result)

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Source: {source}")
        print(f"Characters: {result.char_count}  |  spaCy tokens: {result.n_tokens}  |  sentences: {result.n_sentences}")
        print("\n--- Syntactic depth (dependency tree) ---")
        for k, v in result.syntactic_depth.items():
            print(f"  {k}: {v}")
        print("\n--- Burstiness (lemma gap Fano) ---")
        for k, v in result.burstiness.items():
            print(f"  {k}: {v}")
        print("\n--- Lexical richness ---")
        print(f"  MTLD: {result.lexical_richness['mtld']:.4f}")
        print(f"  HD-D (HDD): {result.lexical_richness['hdd']:.4f}")


if __name__ == "__main__":
    main()
