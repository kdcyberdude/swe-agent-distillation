"""Compare a declared native prefill chunk with stock Gemma and a fresh control."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from inference_bench import write
from inference_compare import compare
from inference_mirage_screen import baseline_ready


def cluster_medians(rows):
    return {name: statistics.median(r["cluster_tokens_per_second"] for r in rows
            if r["sample"].split(".")[0] == name) for name in ("short", "batch", "long")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    baseline_ready(Path(spec["baseline_job"]), Path(spec["baseline_audit"]))
    if os.environ["CUDA_VISIBLE_DEVICES"].split(",") != spec["gpu_uuids"]:
        raise ValueError("Reserve the six pinned GPU UUIDs, excluding GPU6")
    model, chunk = spec["model"], spec["prefill_chunk_tokens"]
    if (model, chunk) not in (("small", 8192), ("large", 512)):
        raise ValueError("Use only the bounded DP6/PP6 prefill hypotheses")
    args.output.mkdir(parents=True, exist_ok=False)
    entry = Path(__file__).with_name("inference_bench.py")
    for label, value in (("candidate", chunk), ("stock_after", 2048)):
        command = [sys.executable, str(entry), "suite", "--models", model,
                   "--prefill-chunk-tokens", str(value), "--output", str(args.output / label)]
        with (args.output / f"{label}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           timeout=600, check=True)
    before = Path(spec["baseline_job"]) / "worker"
    cases = [f"small-gpu{i}" for i in range(6)] if model == "small" else ["large-pp6"]
    comparisons = {}
    for label, value in (("candidate", chunk), ("stock_after", 2048)):
        comparisons[label] = {case: compare(before / case, args.output / label / case,
                                            prefill_chunks=(2048, value)) for case in cases}
    write(args.output / "comparisons.json", comparisons)
    if model == "small":
        cluster = {}
        for label, directory in (("stock_before", before), ("candidate", args.output / "candidate"),
                                 ("stock_after", args.output / "stock_after")):
            rows = json.loads((directory / "small-cluster.json").read_text())
            cluster[label] = cluster_medians(rows)
        write(args.output / "cluster_medians.json", cluster)
    write(args.output / "completion.json", {"completed": True, "promoted": False,
        "scope": "Native scheduling/chunk performance and unchanged frozen output screens. "
                 "Full paired task quality is still required for a proposed best configuration."})


if __name__ == "__main__":
    main()
