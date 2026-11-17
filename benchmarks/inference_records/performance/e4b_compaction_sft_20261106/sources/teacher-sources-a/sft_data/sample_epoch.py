"""Create one reproducible SFT epoch using external validation feedback.

Pass-rate feedback may only come from the non-evaluation validation JSONL
produced by build_seed.py. Validation loss is recorded for diagnosis but does
not by itself cause a sampling change.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from admission import load_protected, normalized_repo, normalized_text, rejection_reason, write_jsonl


# Nine broad families from eval_129_taxonomy.md. The small general fraction
# sustains navigation/editing behavior across specific areas.
EVAL_COUNTS = {
    "dependency_compatibility": 37,
    "routing_lifecycle": 18,
    "api_contract": 8,
    "docs_release": 4,
    "rendering_widgets": 25,
    "console_interaction": 11,
    "diagnostics_syntax": 12,
    "http_semantics": 10,
    "transport_connections": 4,
}
GENERAL_FRACTION = 0.05


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def task_key(row: dict) -> str:
    source = row["source"]
    return normalized_repo(source["repo"]) + "\0" + normalized_text(source["task_text"])


def make_probabilities(families: set[str], metrics: dict | None) -> dict[str, float]:
    targeted = {family: count for family, count in EVAL_COUNTS.items() if family in families}
    total = sum(targeted.values())
    if not total:
        raise ValueError("No nine-family training records found")
    base = {family: (1 - GENERAL_FRACTION) * count / total for family, count in targeted.items()}
    if "general_repair" in families:
        base["general_repair"] = GENERAL_FRACTION
    else:
        base = {family: value / (1 - GENERAL_FRACTION) for family, value in base.items()}
    observations = (metrics or {}).get("families", {})
    weighted = {}
    for family, probability in base.items():
        item = observations.get(family, {})
        attempts = item.get("attempts", 0)
        passes = item.get("passes", 0)
        if not isinstance(attempts, int) or not isinstance(passes, int) or attempts < 0 or not 0 <= passes <= attempts:
            raise ValueError(f"Invalid validation attempts/passes for {family}")
        # Beta(1,1) smoothing plus a sample-size shrinkage prevents a few
        # validation failures from dominating an epoch.
        posterior = (passes + 1) / (attempts + 2)
        confidence = attempts / (attempts + 20)
        multiplier = 1 + 2 * (1 - posterior) * confidence if attempts else 1
        weighted[family] = probability * min(2.0, multiplier)
    normalizer = sum(weighted.values())
    return {family: value / normalizer for family, value in weighted.items()}


def sample(rows: list[dict], probabilities: dict[str, float], *, size: int, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    pools: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        pools[row["axes"]["family"]].append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    indexes = Counter()
    repeats = Counter()
    selected = []
    while len(selected) < size:
        available = [family for family, pool in pools.items()
                     if family in probabilities and indexes[family] < 3 * len(pool)]
        if not available:
            break
        family = rng.choices(available, weights=[probabilities[family] for family in available])[0]
        pool = pools[family]
        index = indexes[family]
        if index and index % len(pool) == 0:
            rng.shuffle(pool)
        row = pool[index % len(pool)]
        selected.append(row)
        indexes[family] += 1
        repeats[task_key(row)] += 1
    return selected, {"sampled_family_counts": dict(sorted(indexes.items())),
                      "unique_tasks": len(repeats), "repeated_draws": len(selected) - len(repeats),
                      "max_task_exposure": max(repeats.values(), default=0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, help="JSON from external validation; omit for base mixture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--size", type=int, default=0, help="Default: number of train records")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.size < 0:
        parser.error("--size must be nonnegative")
    if len({path.resolve() for path in (args.train, args.validation, args.output, args.report)}) != 4:
        parser.error("Input and output paths must differ")
    train = read_jsonl(args.train)
    validation = read_jsonl(args.validation)
    protected = load_protected()
    for name, rows in (("train", train), ("validation", validation)):
        for index, row in enumerate(rows):
            reason = rejection_reason(row, protected)
            if reason:
                raise ValueError(f"{name} record {index} rejected: {reason}")
    overlap = {task_key(row) for row in train} & {task_key(row) for row in validation}
    if overlap:
        raise ValueError(f"Train and validation share {len(overlap)} source tasks")
    repo_overlap = {normalized_repo(row["source"]["repo"]) for row in train} & {
        normalized_repo(row["source"]["repo"]) for row in validation}
    if repo_overlap:
        raise ValueError(f"Train and validation share {len(repo_overlap)} repositories")
    validation_sha256 = hashlib.sha256(args.validation.read_bytes()).hexdigest()
    metrics = json.loads(args.metrics.read_text()) if args.metrics else None
    if metrics is not None and metrics.get("validation_sha256") != validation_sha256:
        raise ValueError("Validation metrics do not match the supplied validation file")
    if metrics is not None:
        validation_families = Counter(row["axes"]["family"] for row in validation)
        for family, item in metrics.get("families", {}).items():
            if item.get("attempts", 0) > validation_families[family]:
                raise ValueError(f"Validation attempts for {family} exceed distinct held-out tasks")
    probabilities = make_probabilities({row["axes"]["family"] for row in train}, metrics)
    selected, sample_report = sample(train, probabilities, size=args.size or len(train), seed=args.seed)
    write_jsonl(args.output, selected)
    report = {"train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
              "validation_sha256": validation_sha256,
              "metrics_sha256": hashlib.sha256(args.metrics.read_bytes()).hexdigest() if args.metrics else None,
              "size_requested": args.size or len(train), "size_written": len(selected),
              "seed": args.seed, "family_probabilities": probabilities, **sample_report}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), "size": len(selected),
                      "family_counts": sample_report["sampled_family_counts"]}))


if __name__ == "__main__":
    main()
