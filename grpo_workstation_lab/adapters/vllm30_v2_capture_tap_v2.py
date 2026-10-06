"""Prospective V2 PP-last sampler tap for one ordinary, neutral text request.

The caller must use the source-pinned V2 patch in an isolated vLLM process.
The existing V1 terminal and HTTP join remain separate, required witnesses.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

from vllm30_capture_tap_v1 import _write, native_terminal as _native_terminal
from live_sampler_binding_v1 import bind_http_completion
from vllm30_v2_natural4_warmup_v1 import classify_request, require_known_warmup_id


def register(runner, req):
    if not runner.is_last_pp_rank or req.sampling_params is None:
        raise ValueError("last-rank text sampling request required")
    if classify_request(req):
        if getattr(runner, "_grpo_v2_warmup_seen", False):
            raise ValueError("duplicate internal sampler warmup at sampler tap")
        runner._grpo_v2_warmup_seen = True
        runner._grpo_v2_warmup_ids = {req.req_id}
        return
    if not hasattr(runner, "_grpo_v2_requests"):
        runner._grpo_v2_requests = {}
    if req.req_id in runner._grpo_v2_requests:
        raise ValueError("V2 request reuse/resumption requires new witness")
    ids = req.prompt_token_ids
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("exact prompt IDs missing")
    params = req.sampling_params
    controls = {key: getattr(params, key) for key in (
        "temperature", "top_p", "top_k", "min_p", "presence_penalty",
        "frequency_penalty", "repetition_penalty")}
    if (params.n != 1 or params.logprobs is None or
            controls != {"temperature": 1.0, "top_p": 1.0, "top_k": 0,
                         "min_p": 0.0, "presence_penalty": 0.0,
                         "frequency_penalty": 0.0, "repetition_penalty": 1.0} or
            any(getattr(params, name, None) for name in (
                "allowed_token_ids", "bad_words", "extra_args", "logit_bias",
                "trace_decode_token_ids", "repetition_detection", "structured_outputs",
                "logits_processors", "min_tokens"))):
        raise ValueError("only neutral one-choice logprob sampling admitted")
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    runner._grpo_v2_requests[req.req_id] = {
        "prompt_sha256": digest, "prompt_token_count": len(ids),
        "requested": controls,
    }


def capture_postprocess(runner, input_batch, async_output, grammar_output):
    """Call after postprocess_sampled; observe async D2H data and live state."""
    warmup_ids = getattr(runner, "_grpo_v2_warmup_ids", set())
    ids = input_batch.req_ids
    if any(require_known_warmup_id(req_id, warmup_ids) for req_id in ids):
        if ids != ["_warmup_0_"]:
            raise ValueError("mixed or changed internal sampler warmup batch")
        return  # Internal kernel exercise emits no actor worker receipt.
    if not runner.is_last_pp_rank or runner.sampler is None:
        raise ValueError("last PP rank required")
    if (runner.speculator is not None or runner.num_speculative_steps or
            runner.adaptive_verification is not None or runner.batch_sharder is not None or
            runner.vllm_config.parallel_config.enable_dbo or
            runner.vllm_config.parallel_config.use_ubatching or
            runner.vllm_config.scheduler_config.async_scheduling or
            grammar_output is not None or input_batch.num_draft_tokens != 0 or
            input_batch.has_structured_output_reqs or
            runner.sampler.trace_replay_state is not None or
            runner.sampler.logprobs_mode != "raw_logprobs"):
        raise ValueError("ordinary V2 sampler path required")
    async_output.copy_event.synchronize()
    counts = async_output.num_sampled_tokens_np.tolist()
    tokens = async_output.sampled_token_ids.tolist()
    scores = async_output.logprobs_tensors
    if scores is None:
        raise ValueError("raw selected scores absent")
    if len(counts) != len(input_batch.req_ids) or len(tokens) != len(counts):
        raise ValueError("V2 request/row layout differs")
    states = runner.sampler.sampling_states
    penalties = runner.sampler.penalties_state
    for row, (req_id, count) in enumerate(zip(input_batch.req_ids, counts, strict=True)):
        if count not in (0, 1):
            raise ValueError("multi-token or speculative row")
        if count == 0:
            continue  # Chunked prefill emitted no committed output.
        slot = int(input_batch.idx_mapping_np[row])
        if runner.req_states.req_id_to_index.get(req_id) != slot:
            raise ValueError("request/slot identity differs")
        witness = runner._grpo_v2_requests.get(req_id)
        if witness is None:
            raise ValueError("registered request missing")
        if (float(states.temperature.np[slot]) != 1.0 or
                float(states.top_p.np[slot]) != 1.0 or
                int(states.top_k.np[slot]) != runner.sampler.sampling_states.vocab_size or
                float(states.min_p.np[slot]) != 0.0 or
                bool(runner.sampler.needs_logits_processing[slot]) or
                bool(penalties.use_penalty[slot]) or
                int(states.num_logprobs[slot]) < 0):
            raise ValueError("effective V2 sampling controls differ")
        token = int(tokens[row][0])
        selected = int(scores.logprob_token_ids[row][0])
        score = float(scores.logprobs[row][0])
        if token < 0 or selected != token or not math.isfinite(score) or score > 0:
            raise ValueError("selected raw score/token row differs")
        length = int(runner.req_states.total_len.gpu[slot].item())
        prompt_len = int(runner.req_states.prompt_len.np[slot])
        position = length - prompt_len - 1
        committed = int(runner.req_states.all_token_ids.gpu[slot, length - 1].item())
        if position < 0 or committed != token or prompt_len != witness["prompt_token_count"]:
            raise ValueError("postprocessed token or position differs")
        step = {"kind": "worker_step", "pid": os.getpid(),
                "native_request_id": req_id, "request_id": req_id,
                "row": row, "position": position, "sampled_token_id": token,
                "raw_model_logprob": score, "sampling_logprob": score,
                "density_basis": "neutral_raw_equals_sampling",
                "prompt_sha256": witness["prompt_sha256"],
                "prompt_token_count": prompt_len, "requested": witness["requested"],
                "effective": {"temperature": 1.0, "top_p": 1.0,
                              "top_k": runner.sampler.sampling_states.vocab_size,
                              "min_p": 0.0}}
        _write("worker", req_id, position, step)


def native_terminal(req_state, finish_reason, stop_reason):
    req_id = getattr(req_state, "request_id", None)
    if isinstance(req_id, str) and req_id.startswith("_warmup"):
        raise ValueError("internal sampler warmup reached external native terminal")
    return _native_terminal(req_state, finish_reason, stop_reason)


def bind_captured_completion(*, steps, terminal, request_body, response, http_status):
    """Join V2's internal worker ID to the native terminal and external HTTP ID."""
    if not isinstance(terminal, dict) or terminal.get("kind") != "native_terminal":
        raise ValueError("native terminal receipt missing")
    native_id = terminal.get("native_request_id")
    external_id = terminal.get("request_id")
    if (not isinstance(native_id, str) or not native_id or
            not isinstance(external_id, str) or not external_id or
            not isinstance(steps, list) or not steps or
            any(not isinstance(step, dict) or
                step.get("native_request_id") != native_id or
                step.get("request_id") != native_id for step in steps)):
        raise ValueError("worker/native request identity differs")
    if [step.get("sampled_token_id") for step in steps] != terminal.get(
            "generated_token_ids"):
        raise ValueError("worker/native cumulative tokens differ")

    # Keep the durable worker receipts untouched; only the verified copies use
    # the external ID expected by the existing HTTP/token/score validator.
    external_steps = [dict(step, request_id=external_id) for step in steps]
    result = bind_http_completion(
        request_id=external_id, steps=external_steps,
        request_body=request_body, response=response, http_status=http_status,
        native_finish_reason=terminal.get("finish_reason"))
    if result["generated_token_ids"] != terminal["generated_token_ids"]:
        raise ValueError("native/HTTP cumulative tokens differ")
    return {**result, "native_request_id": native_id,
            "external_request_id": external_id}


__all__ = ["register", "capture_postprocess", "native_terminal",
           "bind_captured_completion"]
