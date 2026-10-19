"""Strict native/candidate pairing for identical real-history replay workloads."""
import argparse
import json
import math
from pathlib import Path

from inference_bench import write
from inference_tool_readout import readout

WORKERS = {"fp8_tiles": "inference_qwen_fp8_worker.QwenFp8TileWorker",
           "pp_memory": "inference_gemma_pp_memory.GemmaPipelineMemoryWorker", "native_qwen": None}


def compare(before, after, kind):
    reference, candidate = readout(before), readout(after)
    expected_model = "large" if kind == "pp_memory" else "qwen"
    if reference["model"] != expected_model or candidate["model"] != expected_model:
        raise ValueError("Unexpected model for the declared candidate")
    a, b = (p / "worker/engine0" for p in (before, after))
    prov_a, prov_b = (json.loads((p / "provenance.json").read_text()) for p in (a, b))
    configs = [dict(p["config"]) for p in (prov_a, prov_b)]
    if [p.pop("worker_cls", None) for p in configs] != [None, WORKERS[kind]] or configs[0] != configs[1]:
        raise ValueError("Only the declared worker can change in this comparison")
    for key in ("data_sha256", "session_ids", "versions", "weights", "model_config_sha256",
                "CUDA_VISIBLE_DEVICES", "VLLM_ENABLE_V1_MULTIPROCESSING"):
        if prov_a[key] != prov_b[key]:
            raise ValueError(f"Unmatched replay provenance: {key}")
    pairs = []
    for policy in ("cold_before", "warm", "cold_after"):
        for turn in range(3):
            rows = [json.loads((p / f"{policy}.{turn}.json").read_text()) for p in (a, b)]
            for left, right in zip(rows[0]["replies"], rows[1]["replies"], strict=True):
                for key in ("session_id", "prompt_tokens", "sampling_parameters"):
                    if left[key] != right[key]:
                        raise ValueError(f"Unmatched request {key}")
                if not left["logprobs"] or not right["logprobs"]:
                    raise ValueError("Frozen logprob screen requires measured logprobs")
                if any(len(r["logprobs"]) != len(r["token_ids"]) for r in (left, right)):
                    raise ValueError("Incomplete per-token logprob record")
                finite = all(math.isfinite(v) for r in (left, right) for step in r["logprobs"] for v in step.values())
                errors = [abs(x[k] - y[k]) for x, y in zip(left["logprobs"], right["logprobs"])
                          for k in x.keys() & y.keys()]
                identical = left["token_ids"] == right["token_ids"]
                max_error = max(errors, default=None)
                matching_sets = all(x.keys() == y.keys() for x, y in zip(left["logprobs"], right["logprobs"]))
                pairs.append(dict(policy=policy, turn=turn, session_id=left["session_id"],
                    tokens_identical=identical, finite=finite, topk_sets_identical=matching_sets,
                    max_common_logprob_error=max_error,
                    first_differing_token=next((i for i, (x, y) in enumerate(zip(left["token_ids"], right["token_ids"]))
                                                if x != y), None if identical else min(len(left["token_ids"]), len(right["token_ids"]))),
                    frozen_screen_passed=finite and identical and matching_sets and max_error is not None and max_error <= .0005))
    if len(pairs) != 54:
        raise ValueError("Require all 54 request pairs")
    performance = {}
    for policy in ("cold_before", "warm", "cold_after"):
        x, y = (p["summaries"][policy] for p in (reference, candidate))
        performance[policy] = dict(reference_seconds=x["fleet_generation_seconds"],
            candidate_seconds=y["fleet_generation_seconds"],
            measured_latency_ratio=x["fleet_generation_seconds"] / y["fleet_generation_seconds"],
            reference_output_tokens=x["generated_tokens"], candidate_output_tokens=y["generated_tokens"],
            equal_generated_work=all(p["tokens_identical"] for p in pairs if p["policy"] == policy),
            reference_preemptions=x["preemptions"], candidate_preemptions=y["preemptions"])
    return dict(candidate=kind, reference_job=str(before), candidate_job=str(after),
        performance=performance, pairs=pairs, identical_pairs=sum(p["tokens_identical"] for p in pairs),
        frozen_screen_passed=all(p["frozen_screen_passed"] for p in pairs), promoted=False,
        scope="Paired replay and unchanged frozen exact/logprob diagnostic. Natural output work "
              "must match before interpreting latency ratios as equal-work speedups. "
              "Broader functional quality and causal numerical evidence remain separate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--candidate", choices=tuple(WORKERS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.before, args.after, args.candidate))
