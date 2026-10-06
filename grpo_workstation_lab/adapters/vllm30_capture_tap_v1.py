"""Prospective, opt-in vLLM 0.30 worker/native-terminal receipt tap.

Only an isolated, separately admitted service with the pinned source patch may
call these functions. A CPU test cannot establish resident-worker provenance.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from live_sampler_binding_v1 import bind_worker_step, bind_http_completion


def _write(kind, request_id, position, receipt):
    root = Path(os.environ["GRPO_LAB_CAPTURE_DIR"])
    if not root.is_absolute() or not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("capture directory must be existing, absolute, private")
    digest = hashlib.sha256(request_id.encode()).hexdigest()[:24]
    name = f"{kind}-{os.getpid()}-{digest}-{position}.json"
    payload = json.dumps(receipt, sort_keys=True, allow_nan=False).encode() + b"\n"
    fd = os.open(root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        (root / name).unlink(missing_ok=True)
        raise
    return name


def worker_step(runner, sampler_output, row, committed_ids, position):
    """Called after vLLM synchronous bookkeeping commits exactly one token."""
    request_id = runner.input_batch.req_ids[row]
    state = runner.requests[request_id]
    step = bind_worker_step(
        request_id=request_id, req_ids=runner.input_batch.req_ids, row=row,
        position=position, params=state.sampling_params,
        metadata=runner.input_batch.sampling_metadata,
        sampler_output=sampler_output, committed_ids=committed_ids,
        spec_decode_metadata=None if runner._grpo_lab_capture_ordinary else True,
        logprobs_mode=runner.sampler.logprobs_mode,
        async_scheduling=runner.use_async_scheduling,
    )
    if state.output_token_ids[position] != step["sampled_token_id"]:
        raise ValueError("worker append differs from sampler row")
    step.update({"kind": "worker_step", "pid": os.getpid(),
                 "prompt_token_count": state.num_prompt_tokens,
                 "native_request_id": request_id})
    _write("worker", request_id, position, step)
    return step


def native_terminal(req_state, finish_reason, stop_reason):
    """Called before vLLM frees the finished engine request."""
    if req_state.detokenizer is None:
        raise ValueError("no generated-token detokenizer")
    ids = list(req_state.detokenizer.output_token_ids)
    if not ids or any(type(x) is not int or x < 0 for x in ids):
        raise ValueError("native cumulative token IDs missing")
    reason = str(finish_reason)
    if reason not in ("stop", "length", "abort", "error", "repetition"):
        raise ValueError("unknown native finish reason")
    receipt = {"kind": "native_terminal", "pid": os.getpid(),
               "request_id": req_state.external_req_id,
               "native_request_id": req_state.request_id,
               "generated_token_ids": ids, "finish_reason": reason,
               "stop_reason": stop_reason}
    _write("terminal", req_state.request_id, len(ids), receipt)
    return receipt


def bind_captured_completion(*, steps, terminal, request_body, response, http_status):
    """Join independent worker and native-engine receipts to final HTTP output."""
    if not isinstance(terminal, dict) or terminal.get("kind") != "native_terminal":
        raise ValueError("native terminal receipt missing")
    request_id = terminal.get("request_id")
    native_id = terminal.get("native_request_id")
    if not isinstance(steps, list) or not steps or not isinstance(native_id, str):
        raise ValueError("worker receipts missing")
    if any(step.get("native_request_id") != native_id for step in steps):
        raise ValueError("worker/native request identity differs")
    if [step.get("sampled_token_id") for step in steps] != terminal.get("generated_token_ids"):
        raise ValueError("worker/native cumulative tokens differ")
    result = bind_http_completion(
        request_id=request_id, steps=steps, request_body=request_body,
        response=response, http_status=http_status,
        native_finish_reason=terminal.get("finish_reason"))
    if result["generated_token_ids"] != terminal["generated_token_ids"]:
        raise ValueError("native/HTTP cumulative tokens differ")
    return result
