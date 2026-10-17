"""Compare retained vLLM samples without equating speed with model quality."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics


def quality(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise ValueError("Quality cohorts must be nonempty and matched")
    identical = True
    errors = []
    for left, right in zip(reference, candidate):
        identical &= left["token_ids"] == right["token_ids"]
        if not left["logprobs"] or not right["logprobs"]:
            raise ValueError("Retained quality log probabilities are required")
        for row in (left, right):
            if len(row["logprobs"]) != len(row["token_ids"]):
                raise ValueError("Incomplete token-level log probabilities")
            if any(not math.isfinite(v) for probabilities in row["logprobs"]
                   for v in probabilities.values()):
                raise ValueError("Non-finite quality log probabilities")
        if left["token_ids"] != right["token_ids"]:
            continue  # Divergent prefixes cannot establish matched logprob error.
        if len(left["logprobs"]) != len(right["logprobs"]):
            raise ValueError("Incomplete token-level log probabilities")
        for a, b in zip(left["logprobs"], right["logprobs"]):
            if a.keys() != b.keys():
                identical = False
            errors.extend(abs(a[k] - b[k]) for k in a.keys() & b.keys())
    return {"greedy_tokens_and_topk_sets_identical": bool(identical),
            "max_common_token_logprob_error": max(errors) if errors else None,
            "scope": "Retained prompt screen only; this does not prove unchanged general quality."}


def compare(reference, candidate, *, prefill_chunks=None, adaptive_prefill=False):
    def read(directory, name):
        return json.loads((directory / name).read_text())
    left, right = read(reference, "provenance.json"), read(candidate, "provenance.json")
    if left["model_config_sha256"] != right["model_config_sha256"] or left["weights"] != right["weights"]:
        raise ValueError("Checkpoint provenance differs")
    if left.get("versions") != right.get("versions"):
        raise ValueError("Runtime versions differ")
    configs = [dict(p["config"]) for p in (left, right)]
    if adaptive_prefill:
        if [p.pop("scheduler_cls", None) for p in configs] != [
                None, "inference_scheduler.AdaptivePrefillScheduler"]:
            raise ValueError("Only the declared native admission policy may differ")
    if prefill_chunks is not None:
        if tuple(p.pop("max_num_batched_tokens") for p in configs) != prefill_chunks:
            raise ValueError("Prefill chunks differ from the declared comparison")
    for config in configs:
        for key in ("tensor_parallel_size", "pipeline_parallel_size", "kv_sharing_fast_prefill",
                    "worker_cls", "disable_custom_all_reduce", "profiler_config"):
            config.pop(key, None)
    if configs[0] != configs[1]:
        raise ValueError("Precision, workload, memory budget or unrelated configuration differs")
    for name in ("short", "batch", "long", "quality"):
        if read(reference, f"{name}.prompts.json") != read(candidate, f"{name}.prompts.json"):
            raise ValueError(f"Prompt cohort differs: {name}")
    rows = []
    for name in ("short", "batch", "long"):
        a = [read(reference, p.name) for p in sorted(reference.glob(f"{name}.[0-9]*.json"))
             if p.stem.removeprefix(f"{name}.").isdigit()]
        b = [read(candidate, p.name) for p in sorted(candidate.glob(f"{name}.[0-9]*.json"))
             if p.stem.removeprefix(f"{name}.").isdigit()]
        if len(a) != len(b) or not a:
            raise ValueError("Timing repeats must be matched and nonempty")
        for x, y in zip(a, b):
            for key in ("prompt_tokens", "concurrency", "requested_output_tokens", "output_tokens"):
                if x[key] != y[key]:
                    raise ValueError(f"Workload differs: {name}/{key}")
            if x["preemptions"] or y["preemptions"]:
                raise ValueError("Preempted samples require separate interpretation")
        native = statistics.median(x["output_tokens_per_second"] for x in a)
        optimized = statistics.median(x["output_tokens_per_second"] for x in b)
        rows.append({"scenario": name, "native_tokens_per_second": native,
                     "candidate_tokens_per_second": optimized, "speedup": optimized / native,
                     "greedy_tokens_identical": all(
                         [r["token_ids"] for r in x["replies"]] == [r["token_ids"] for r in y["replies"]]
                         for x, y in zip(a, b))})
    screen = quality(read(reference, "quality.json"), read(candidate, "quality.json"))
    error = screen["max_common_token_logprob_error"]
    screen["retained_model_screen_passed"] = (
        all(row["greedy_tokens_identical"] for row in rows) and
        screen["greedy_tokens_and_topk_sets_identical"] and error is not None and error <= .0005)
    screen["frozen_logprob_error_limit"] = .0005
    return {"timings": rows, "quality_screen": screen,
            "reference_provenance": left, "candidate_provenance": right}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
