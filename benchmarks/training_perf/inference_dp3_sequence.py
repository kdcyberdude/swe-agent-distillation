"""Compare three 5090 QAT replicas with PP6 at identical global work."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import subprocess
import sys

from inference_bench import aggregate_replicas, write


def compare_global(control, replica_dirs):
    reference = json.loads((control / "provenance.json").read_text())
    for directory in replica_dirs:
        candidate = json.loads((directory / "provenance.json").read_text())
        for key in ("weights", "model_config_sha256", "versions"):
            if reference[key] != candidate[key]:
                raise ValueError("Checkpoint or version provenance differs")
        a, b = [dict(p["config"]) for p in (reference, candidate)]
        if (a.pop("pipeline_parallel_size"), b.pop("pipeline_parallel_size")) != (6, 1) or a != b:
            raise ValueError("Only PP6 to PP1 may change in this comparison")
    reports = []
    aggregate = aggregate_replicas(replica_dirs)
    for name in ("short", "batch", "long"):
        def prompts(directory):
            return json.loads((directory / f"{name}.prompts.json").read_text())
        expected = Counter(tuple(p["prompt_token_ids"]) for p in prompts(control))
        actual = Counter(tuple(p["prompt_token_ids"]) for d in replica_dirs for p in prompts(d))
        if expected != actual:
            raise ValueError("Global prompt work differs")
        native, candidate = [], []
        for repeat in range(3):
            sample = f"{name}.{repeat}.json"
            a = json.loads((control / sample).read_text())
            b = [json.loads((d / sample).read_text()) for d in replica_dirs]
            if any(row["preemptions"] for row in [a, *b]):
                raise ValueError("Preempted samples cannot qualify this comparison")
            if a["output_tokens"] != sum(row["output_tokens"] for row in b):
                raise ValueError("Global output work differs")
            native.append(a["output_tokens_per_second"])
            candidate.append(next(row["cluster_tokens_per_second"] for row in aggregate if row["sample"] == sample))
        reports.append({"scenario": name, "global_concurrency": sum(expected.values()),
                        "native_tokens_per_second": statistics.median(native),
                        "candidate_tokens_per_second": statistics.median(candidate),
                        "speedup": statistics.median(candidate) / statistics.median(native)})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name("inference_bench.py")
    # Test fit first, retaining startup failures before paying for a new control.
    for phase, extra in (("dp3", ["--large-layout", "dp3"]),
                         ("control", ["--cohort", "large-dp3-control"])):
        with (args.output / f"{phase}.log").open("w") as log:
            subprocess.run([sys.executable, str(script), "suite", "--models", "large", *extra,
                            "--gpu-memory-utilization", ".92",
                            "--output", str(args.output / phase)], stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=900)
    replicas = [args.output / "dp3" / f"large-dp3-gpu{i}" for i in (0, 1, 5)]
    write(args.output / "comparison.json", compare_global(args.output / "control/large-pp6", replicas))
    write(args.output / "completion.json", {"completed": True, "promoted": False,
          "scope": "Matched global3/6/3 requests,128 outputs/request,original QAT/BF16/KV/context. "
                   "Both layouts use92% memory utilization; all0-5 reserved, "
                   "DP3 computes on physical5090 GPUs0/1/5. Quality remains required."})


if __name__ == "__main__":
    main()
