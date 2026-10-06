"""Opt-in one-request completion bridge to native V2 trace replay.

Only the root-declared exact P/T request is admitted. The trace controls which
tokens are committed; raw CURRENT model scores still come from native logits.
"""
import hashlib
import json
import os
from pathlib import Path

import native_current_density_probe_v1 as source

IDENT = "RESUMTRACENATIVE5090V1"
UNIT = "grpo-lab-resumtracenative5090v1.service"
OUT = source.LAB / "experiments" / IDENT
REQUEST_ID = "resumtrace-native35-v1"
PROTOCOL = source.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/protocol.py"
SAMPLER = source.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py"
TRACE = source.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/trace_replay.py"


def admission():
    path = Path(os.environ["GRPO_LAB_NATIVE_TRACE_MANIFEST"]).resolve()
    row = source.load(path)
    source.require(path == OUT / "manifest.json" and row["id"] == IDENT and row["unit"] == UNIT
        and row.get("root_authorized_once") is True and row["trace_request_count"] == 1
        and row["trace_request_id"] == REQUEST_ID and row["trace_case_index"] == 0
        and row["trace_case_configuration"] == {"path": str(source.selected.CONFIG), "sha256": source.CONFIG_SHA}
        and os.environ.get("INVOCATION_ID") and UNIT in Path("/proc/self/cgroup").read_text(),
        "Exact root-owned one-request trace scope required")
    for path in (Path(__file__), source.selected.CONFIG, PROTOCOL, SAMPLER, TRACE):
        relative = str(path.relative_to(source.ROOT))
        source.require(row["source_sha256"].get(relative) == source.sha(path), "Trace source pin changed: " + relative)
    case = source.load(source.selected.CONFIG)["cases"][0]
    source.require(len(case["prompt"]) == 12109 and len(case["generated"]) == 35
        and len(case["prompt"]) + len(case["generated"]) <= 32768, "Original whole historical P/T scope changed")
    return row, case


def attach_trace(request, params, case):
    source.require(request.request_id == REQUEST_ID and request.prompt == case["prompt"]
        and request.n == 1 and request.echo is False and request.logprobs == 0
        and request.prompt_logprobs is None and request.max_tokens == len(case["generated"])
        and request.add_special_tokens is False and request.return_token_ids is True
        and request.return_tokens_as_token_ids is True and params.trace_decode_token_ids is None
        and params.max_tokens == len(case["generated"]) and params.ignore_eos is True,
        "Only declared exact integer prompt and full trace length admitted")
    expected = {"temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
        "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1, "n": 1}
    source.require(all(getattr(params, key) == value for key, value in expected.items())
        and params.logprobs == 0 and params.prompt_logprobs is None
        and not any(getattr(params, key, None) for key in ("extra_args", "allowed_token_ids", "logit_bias",
            "bad_words", "min_tokens", "structured_outputs", "logits_processors", "repetition_detection")),
        "Raw unmodified CURRENT policy controls required")
    params.trace_decode_token_ids = list(case["generated"])
    return params


def request_body(case):
    return {"model": source.MODEL, "request_id": REQUEST_ID, "prompt": case["prompt"],
        "max_tokens": len(case["generated"]), "echo": False, "logprobs": 0,
        "temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0, "n": 1, "stream": False,
        "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1,
        "stop": [], "stop_token_ids": [], "ignore_eos": True, "min_tokens": 0,
        "add_special_tokens": False, "return_token_ids": True, "return_tokens_as_token_ids": True,
        "skip_special_tokens": False, "watermarking": False, "seed": case["seed"]}


def install():
    manifest, case = admission()
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    original = CompletionRequest.to_sampling_params
    source.require(not getattr(original, "_grpo_native_trace_bridge", False), "Duplicate trace bridge install")
    def bridged(request, *args, **kwargs):
        params = attach_trace(request, original(request, *args, **kwargs), case)
        source.save(OUT / "imports" / f"trace-protocol-{os.getpid()}.json", {
            "kind": "actual_declared_completion_native_trace_forwarding", "pid": os.getpid(),
            "invocation_id": os.environ["INVOCATION_ID"], "request_id": REQUEST_ID,
            "prompt_sha256": hashlib.sha256(json.dumps(case["prompt"], separators=(",", ":")).encode()).hexdigest(),
            "trace_token_ids": params.trace_decode_token_ids, "prompt_tokens": len(case["prompt"]),
            "raw_current_policy_logprobs_requested": True, "forced_replay_not_behavior_sampling": True,
            "source_sha256": manifest["source_sha256"]})
        return params
    bridged._grpo_native_trace_bridge = True
    CompletionRequest.to_sampling_params = bridged
