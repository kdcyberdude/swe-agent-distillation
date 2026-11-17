# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "scikit-learn>=1.6"]
# ///
"""Audit shortlisted issue text against the 129 protected issues.

This is an additional lexical screen, not a proof against paraphrases. It
writes scores and counts only; protected issue text stays out of the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from admission import PROTECTED_TASKS, PROTECTED_IDS, rejection_reason, load_protected


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be in (0,1)")
    protected = load_protected()
    if len(protected["ids"]) != 129:
        raise ValueError("Expected exactly 129 protected tasks")
    examples = read_jsonl(args.train) + read_jsonl(args.validation)
    for index, example in enumerate(examples):
        reason = rejection_reason(example, protected)
        if reason:
            raise ValueError(f"Source row {index} failed admission: {reason}")
    heldout = read_jsonl(PROTECTED_TASKS)
    source_texts = [row["source"]["task_text"] for row in examples]
    heldout_texts = [row["problem_statement"] for row in heldout]
    vectorizer = TfidfVectorizer(ngram_range=(2, 4), analyzer="word", sublinear_tf=True)
    matrix = vectorizer.fit_transform(heldout_texts + source_texts)
    scores = cosine_similarity(matrix[len(heldout):], matrix[:len(heldout)]).max(axis=1)
    report = {"algorithm": "word_tfidf_cosine_2_to_4_grams", "protected_tasks": len(heldout),
              "source_tasks": len(examples), "threshold": args.threshold,
              "above_threshold": int((scores >= args.threshold).sum()),
              "max_similarity": float(scores.max()) if len(scores) else 0.0,
              "p90_similarity": float(np.quantile(scores, 0.9)) if len(scores) else 0.0,
              "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
              "validation_sha256": hashlib.sha256(args.validation.read_bytes()).hexdigest(),
              "protected_ids_sha256": hashlib.sha256(PROTECTED_IDS.read_bytes()).hexdigest()}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if report["above_threshold"]:
        raise SystemExit("Near-duplicate audit requires manual review")


if __name__ == "__main__":
    main()
