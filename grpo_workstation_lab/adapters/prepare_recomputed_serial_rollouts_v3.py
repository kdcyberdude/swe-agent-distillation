"""Bind actor captures and every accepted/rejected summary to the frozen compactor."""

from types import FunctionType

import prepare_recomputed_serial_rollouts_v1 as prior
import qat_recomputed_serial_execution_v4 as control
import qat_recomputed_serial_update_v2 as learner

ROOT, LAB, BASE = control.ROOT, control.LAB, control.BASE
capture = prior.capture
argparse, Path, json = prior.argparse, prior.Path, prior.json
tempfile, hashlib, SimpleNamespace = prior.tempfile, prior.hashlib, prior.SimpleNamespace


def clone(function):
    value = FunctionType(function.__code__, globals(), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


option = clone(prior.option)
_collect = clone(prior.collect)
write, main = clone(prior.write), clone(prior.main)


def collect(path):
    manifest = control.load(path)
    episodes = manifest.get("episodes")
    control.require(isinstance(episodes, list) and len(episodes) == 6
        and all(type(e.get("seed")) is int for e in episodes), "Six original integer seeds are required")
    alias = manifest.get("served_model_alias")
    for episode in episodes:
        directory = Path(episode["run_dir"])
        result = control.load(directory / "result.json")
        requests_all = capture.jsonl(directory / "context_requests.jsonl")
        for request in requests_all:
            if request.get("request_kind") in {"summary_chunk", "summary_chunk_rejected", "summary", "summary_rejected"}:
                control.require(all(request.get(key) == expected for key, expected in {
                    "task_id": manifest["task_id"], "rollout_id": result["rollout_id"],
                    "policy_base": BASE.name, "policy_precision": "quantized",
                    "served_model": BASE.name, "policy_version": "frozen_base",
                    "checkpoint_id": control.BASE_SHA}.items()),
                    "Frozen compactor task, rollout or policy identity differs")
        calls = capture.jsonl(directory / "training_calls.jsonl")
        requests = [r for r in requests_all if r.get("request_kind") == "agent"]
        control.require(bool(calls) and len(calls) == len(requests), "Complete paired actor calls are required")
        for call, request in zip(calls, requests):
            sampling = call.get("sampling") or {}
            budget = request.get("max_tokens")
            control.require(sampling.get("temperature") == sampling.get("top_p") == 1
                and type(sampling.get("seed")) is int and sampling["seed"] == episode["seed"]
                and sampling.get("top_k") == 0
                and request.get("temperature") == request.get("top_p") == 1
                and type(request.get("seed")) is int and request["seed"] == episode["seed"]
                and call.get("served_model") == request.get("served_model") == alias
                and call.get("response", {}).get("model") == alias
                and type(budget) is int and 1 <= budget <= 32768 and sampling.get("max_tokens") == budget
                and isinstance(call.get("completion_token_ids"), list)
                and 1 <= len(call["completion_token_ids"]) <= budget,
                "Raw actor sampling, seed, alias or paired output budget differs")
    return _collect(path)


if __name__ == "__main__":
    main()
