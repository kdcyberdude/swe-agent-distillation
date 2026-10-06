"""Read-only vLLM 0.30 sampler witness for a natural, complete call.

Call ``capture_step`` in the resident worker at Sampler.forward, with the
actual SamplingParams, SamplingMetadata, sampled token and selected raw score.
Call ``finish_call`` after output processing with the complete returned IDs.
This adapter does not hook or run a service and never persists prompt content.
"""

from __future__ import annotations

import math


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def scalar(value):
    if hasattr(value, "item"):
        value = value.item()
    require(type(value) in (int, float) and math.isfinite(value), "nonfinite sampler scalar")
    return value


def row(value, index):
    return None if value is None else scalar(value[index])


def capture_step(*, params, metadata, index, sampled_id, raw_logprob, logprobs_mode):
    """Capture observed worker objects, not an HTTP request or config default.

    Call once per committed sampled token. The caller must bind row ``index``
    to the live request ID; this function cannot attest that binding itself.
    """
    require(logprobs_mode == "raw_logprobs", "raw model score mode required")
    require(type(index) is int and index >= 0, "invalid sampler row")
    require(type(sampled_id) is int and sampled_id >= 0, "invalid sampled token")
    raw = scalar(raw_logprob)
    require(raw <= 0, "raw log probability is positive")
    temperature = row(metadata.temperature, index)
    top_p = row(metadata.top_p, index)
    top_k = row(metadata.top_k, index)
    presence = row(metadata.presence_penalties, index)
    frequency = row(metadata.frequency_penalties, index)
    repetition = row(metadata.repetition_penalties, index)
    require(temperature is not None and presence is not None and frequency is not None
            and repetition is not None, "effective sampler field missing")
    requested = {name: scalar(getattr(params, name)) for name in (
        "temperature", "top_p", "top_k", "min_p", "presence_penalty",
        "frequency_penalty", "repetition_penalty")}
    require(requested["temperature"] == temperature and
            requested["presence_penalty"] == presence and
            requested["frequency_penalty"] == frequency and
            requested["repetition_penalty"] == repetition,
            "request/effective sampler mismatch")
    require((top_p is None and requested["top_p"] == 1) or
            (top_p is not None and math.isclose(top_p, requested["top_p"],
                                                rel_tol=1e-6, abs_tol=1e-7)),
            "effective top-p mismatch")
    require((top_k is None and requested["top_k"] == 0) or
            (top_k == requested["top_k"]), "effective top-k mismatch")
    processors = metadata.logitsprocs
    require(processors is not None, "logits processor metadata missing")
    holder = metadata.thinking_budget_state_holder
    thinking_active = holder is not None and holder.has_tracked_requests()
    transforms = {
        "allowed_token_mask": metadata.allowed_token_ids_mask is not None,
        "bad_words": bool(metadata.bad_words_token_ids),
        "logits_processors": bool(processors.argmax_invariant or
                                  processors.non_argmax_invariant),
        "thinking_budget": thinking_active,
        "speculative_tokens": bool(metadata.spec_token_ids and
                                   metadata.spec_token_ids[index]),
        "structured_outputs": getattr(params, "structured_outputs", None) is not None,
        "trace_decode": getattr(params, "trace_decode_token_ids", None) is not None,
        "repetition_detection": getattr(params, "repetition_detection", None) is not None,
        "allowed_token_ids_requested": bool(getattr(params, "allowed_token_ids", None)),
        "bad_words_requested": bool(getattr(params, "bad_words", None)),
        "extra_args": bool(getattr(params, "extra_args", None)),
    }
    neutral = (
        not metadata.all_greedy and temperature == 1 and top_p is None and
        top_k is None and requested["min_p"] == 0 and metadata.no_penalties and
        presence == 0 and frequency == 0 and repetition == 1 and
        not any(transforms.values()) and
        not getattr(params, "min_tokens", 0) and
        not getattr(params, "logit_bias", None)
    )
    return {
        "sampled_token_id": sampled_id,
        "raw_model_logprob": float(raw),
        "sampling_logprob": float(raw) if neutral else None,
        "density_basis": "neutral_raw_equals_sampling" if neutral else "unavailable",
        "effective": {"temperature": temperature, "top_p": top_p,
                      "top_k": top_k, "presence_penalty": presence,
                      "frequency_penalty": frequency,
                      "repetition_penalty": repetition,
                      "all_greedy": bool(metadata.all_greedy),
                      "no_penalties": bool(metadata.no_penalties), **transforms},
        "requested": requested,
    }


def finish_call(*, steps, returned_ids, finish_reason, stop_reason,
                completion_tokens):
    """Require a full terminal decision and exact sampled/returned alignment."""
    require(isinstance(steps, list) and steps, "sampled steps missing")
    require(isinstance(returned_ids, list) and
            all(type(token) is int and token >= 0 for token in returned_ids),
            "returned token IDs missing")
    require(isinstance(finish_reason, str) and finish_reason,
            "terminal finish reason missing")
    # Installed vLLM 0.30 also emits abort, error and repetition. Those are
    # terminal events, but are not clean sampled completions for this contract.
    require(finish_reason in ("stop", "length"),
            f"unclean terminal finish reason: {finish_reason}")
    require(type(completion_tokens) is int and completion_tokens == len(returned_ids),
            "completion usage/returned IDs mismatch")
    sampled = [step["sampled_token_id"] for step in steps]
    require(sampled == returned_ids, "sampled/returned IDs differ, including terminal token")
    require(all(step["sampling_logprob"] is not None for step in steps),
            "actual sampling density unavailable")
    return {"status": "complete_neutral_density", "generated_token_ids": sampled,
            "raw_model_logprobs": [step["raw_model_logprob"] for step in steps],
            "sampling_logprobs": [step["sampling_logprob"] for step in steps],
            "finish_reason": finish_reason, "stop_reason": stop_reason,
            "terminal_token_id": sampled[-1], "sampled_token_count": len(sampled)}
