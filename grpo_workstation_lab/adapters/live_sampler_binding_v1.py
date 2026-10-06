"""CPU-checkable join of one vLLM worker sampler step and final HTTP result.

This does not install a worker hook. The live caller must independently attest
that these objects came from one resident worker and natural request.
"""

from __future__ import annotations

import math

from live_sampler_density_capture_v1 import capture_step, finish_call


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bind_worker_step(*, request_id, req_ids, row, position, params, metadata,
                     sampler_output, committed_ids, spec_decode_metadata,
                     logprobs_mode, async_scheduling=False):
    """Validate one ordinary committed sampler row with its selected score.

    `committed_ids` must come from vLLM's post-discard bookkeeping for this row;
    a raw SamplerOutput by itself may contain a discarded token.
    """
    require(type(request_id) is str and request_id and type(row) is int and row >= 0
            and row < len(req_ids) and req_ids[row] == request_id,
            "worker request/row binding missing")
    require(type(position) is int and position >= 0, "output position missing")
    require(spec_decode_metadata is None and not async_scheduling,
            "ordinary synchronous sampler path required")
    require(getattr(params, "n", None) == 1, "one completion required")
    scores = getattr(sampler_output, "logprobs_tensors", None)
    require(scores is not None, "sampler selected scores missing")
    sampled = int(sampler_output.sampled_token_ids[row][0])
    selected = int(scores.logprob_token_ids[row][0])
    raw = float(scores.logprobs[row][0])
    require(sampled >= 0 and selected == sampled and math.isfinite(raw),
            "sampled ID/selected score row mismatch")
    require(type(committed_ids) is list and committed_ids == [sampled],
            "sampled token was discarded or uncommitted")
    density = capture_step(params=params, metadata=metadata, index=row,
                           sampled_id=sampled, raw_logprob=raw,
                           logprobs_mode=logprobs_mode)
    return {"request_id": request_id, "row": row, "position": position,
            "sampled_token_id": sampled,
            "raw_model_logprob": density["raw_model_logprob"],
            "sampling_logprob": density["sampling_logprob"],
            "density_basis": density["density_basis"],
            "effective": density["effective"], "requested": density["requested"]}


def bind_http_completion(*, request_id, steps, request_body, response, http_status,
                         native_finish_reason):
    """Join final nonstream chat response to position-bound worker receipts.

    The native reason must be separately observed before chat tool parsing can
    turn `stop` into `tool_calls` in the HTTP response.
    """
    require(http_status == 200 and isinstance(response, dict) and
            response.get("id") == request_id, "HTTP/request identity mismatch")
    require(isinstance(steps, list) and steps, "worker steps missing")
    require(isinstance(request_body, dict) and
            request_body.get("model") == response.get("model") and
            request_body.get("stream") is False and request_body.get("n") == 1 and
            request_body.get("logprobs") is True and
            type(request_body.get("top_logprobs")) is int and
            request_body["top_logprobs"] >= 0 and
            request_body.get("return_token_ids") is True and
            request_body.get("return_tokens_as_token_ids") is True,
            "HTTP request controls missing")
    for step in steps:
        require(all(request_body.get(key) == step["requested"][key] for key in
                    ("temperature", "top_p", "top_k", "min_p",
                     "presence_penalty", "frequency_penalty", "repetition_penalty")),
                "HTTP/worker sampling controls differ")
    require(all(step.get("request_id") == request_id and
                step.get("position") == i for i, step in enumerate(steps)),
            "worker request or output position gap/duplicate")
    choices = response.get("choices")
    require(isinstance(choices, list) and len(choices) == 1 and
            choices[0].get("index") == 0, "one final HTTP choice required")
    choice = choices[0]
    require(choice.get("finish_reason") in ("stop", "length", "tool_calls") and
            (choice["finish_reason"] == native_finish_reason or
             choice["finish_reason"] == "tool_calls" and native_finish_reason == "stop"),
            "HTTP/native terminal reason mismatch")
    ids = choice.get("token_ids")
    rows = (choice.get("logprobs") or {}).get("content")
    require(isinstance(ids, list) and isinstance(rows, list) and len(rows) == len(ids),
            "HTTP token IDs or selected scores missing")
    require(len(ids) == len(steps), "HTTP/worker token count mismatch")
    for i, (token, score_row) in enumerate(zip(ids, rows)):
        score = score_row.get("logprob") if isinstance(score_row, dict) else None
        require(type(token) is int and isinstance(score_row, dict) and
                score_row.get("token") == f"token_id:{token}" and
                type(score) in (int, float) and math.isfinite(score) and
                math.isclose(score, steps[i]["raw_model_logprob"],
                             rel_tol=0, abs_tol=1e-6),
                f"HTTP selected token/score differs at position {i}")
    usage = response.get("usage") or {}
    result = finish_call(steps=steps, returned_ids=ids,
                         finish_reason=native_finish_reason,
                         stop_reason=choice.get("stop_reason"),
                         completion_tokens=usage.get("completion_tokens"))
    return {"request_id": request_id, "http_finish_reason": choice["finish_reason"],
            **result}
