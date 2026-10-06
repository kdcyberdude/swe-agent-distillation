"""New trace-only witness; ordinary V5 tap source and behavior pins unchanged."""
import hashlib
import json
import math
import os
from pathlib import Path

import native_autoregressive_trace_bridge_v1 as bridge
import native_current_density_probe_v1 as source
import vllm30_v2_capture_tap_v2 as ordinary

_original_register = ordinary.register
_original_postprocess = ordinary.capture_postprocess
_manifest = None
_case = None


def register(runner, req):
    if ordinary.classify_request(req):
        return _original_register(runner, req)
    params = req.sampling_params
    source.require(runner.is_last_pp_rank and req.prompt_token_ids == _case["prompt"]
        and params.trace_decode_token_ids == _case["generated"] and params.max_tokens == len(_case["generated"])
        and params.prompt_logprobs is None and params.logprobs == 0 and params.n == 1
        and req.req_id.startswith("cmpl-" + bridge.REQUEST_ID + "-0-")
        and params.ignore_eos is True and runner.sampler.trace_replay_state is not None,
        "Exact declared native autoregressive trace required")
    expected = {"temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
        "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}
    source.require(all(getattr(params, key) == value for key, value in expected.items())
        and not any(getattr(params, key, None) for key in ("allowed_token_ids", "bad_words", "extra_args", "logit_bias",
            "min_tokens", "repetition_detection", "structured_outputs", "logits_processors", "thinking_token_budget")),
        "Trace must preserve neutral raw model distribution")
    witness = {"prompt_sha256": hashlib.sha256(json.dumps(_case["prompt"], separators=(",", ":")).encode()).hexdigest(),
        "prompt_token_count": len(_case["prompt"]), "requested": expected,
        "trace_token_ids": list(_case["generated"]), "density_basis": "forced_trace_raw_current_policy_not_behavior_sampling"}
    source.require(not getattr(runner, "_grpo_v2_requests", {}), "Only one external trace request admitted")
    runner._grpo_v2_requests = {req.req_id: witness}
    runner.sampler._grpo_trace_requests = {req.req_id: witness}


def observe_native_call(original, sampler, logits, batch):
    active = getattr(sampler, "_grpo_trace_requests", {})
    if not any(req in active for req in batch.req_ids):
        return original(sampler, logits, batch)
    source.require(len(batch.req_ids) == 1 and logits.ndim == 2 and logits.shape[0] == 1,
        "One declared native logit row required")
    native = batch.req_ids[0]
    slot = int(batch.idx_mapping_np[0])
    position = int(sampler.req_states.total_len.gpu[slot].item()) - int(sampler.req_states.prompt_len.gpu[slot].item())
    if position < 0:  # Chunked prefill has not reached the first action yet.
        return original(sampler, logits, batch)
    source.require(0 <= position < len(_case["generated"]) and sampler.logprobs_mode == "raw_logprobs"
        and not bool(sampler.needs_logits_processing[slot]) and not bool(sampler.penalties_state.use_penalty[slot]),
        "Exact raw current-policy trace position required")
    before = logits.detach().contiguous().view(__import__("torch").uint8).cpu().numpy().tobytes()
    output = original(sampler, logits, batch)
    after = logits.detach().contiguous().view(__import__("torch").uint8).cpu().numpy().tobytes()
    source.require(before == after and output.num_sampled.tolist() == [1]
        and int(output.sampled_token_ids[0][0].item()) == _case["generated"][position]
        and int(output.logprobs_tensors.logprob_token_ids[0][0].item()) == _case["generated"][position],
        "Forced token or byte-identical native CURRENT logits proof differs")
    score = float(output.logprobs_tensors.logprobs[0][0].item())
    source.require(math.isfinite(score) and score <= 0, "Actual native raw CURRENT score missing")
    path = ordinary._write("trace-raw", native, position, {
        "kind": "actual_native_autoregressive_raw_current_logit_score", "pid": os.getpid(),
        "native_request_id": native, "position": position, "selected_token_id": _case["generated"][position],
        "raw_current_model_logprob": score, "raw_logits_shape": list(logits.shape),
        "raw_logits_dtype": str(logits.dtype), "raw_logits_sha256_before": hashlib.sha256(before).hexdigest(),
        "raw_logits_sha256_after": hashlib.sha256(after).hexdigest(), "raw_logits_bytes_unchanged": True,
        "forced_replay_sampling_logprob": 0, "forced_replay_not_behavior_sampling": True,
        "raw_current_density_source": "native compute_topk_scores on the unchanged original model logits",
        "old_behavior_scores_used_as_current": False})
    sampler._grpo_trace_last_raw = (native, position, path, score)
    return output


def capture_postprocess(runner, batch, async_output, grammar):
    if any(ordinary.require_known_warmup_id(req, getattr(runner, "_grpo_v2_warmup_ids", set())) for req in batch.req_ids):
        return _original_postprocess(runner, batch, async_output, grammar)
    source.require(runner.is_last_pp_rank and len(batch.req_ids) == 1 and grammar is None
        and runner.speculator is None and runner.num_speculative_steps == 0
        and runner.adaptive_verification is None and runner.batch_sharder is None
        and not runner.vllm_config.parallel_config.enable_dbo and not runner.vllm_config.parallel_config.use_ubatching
        and not runner.vllm_config.scheduler_config.async_scheduling and batch.num_draft_tokens == 0
        and not batch.has_structured_output_reqs, "Only synchronous native trace path admitted")
    async_output.copy_event.synchronize()
    counts = async_output.num_sampled_tokens_np.tolist()
    if counts == [0]:
        return
    source.require(counts == [1], "Exactly one committed trace token required")
    native = batch.req_ids[0]
    slot = int(batch.idx_mapping_np[0])
    length = int(runner.req_states.total_len.gpu[slot].item())
    position = length - int(runner.req_states.prompt_len.np[slot]) - 1
    token = int(async_output.sampled_token_ids[0][0])
    score = float(async_output.logprobs_tensors.logprobs[0][0])
    raw_native, raw_position, raw_path, raw_score = runner.sampler._grpo_trace_last_raw
    source.require(native == raw_native and position == raw_position and token == _case["generated"][position]
        and int(runner.req_states.all_token_ids.gpu[slot, length - 1].item()) == token
        and int(async_output.logprobs_tensors.logprob_token_ids[0][0]) == token and score == raw_score,
        "Postprocessed committed trace/current score differs from direct native sampler")
    ordinary._write("trace-worker", native, position, {"kind": "actual_committed_native_trace_current_density",
        "pid": os.getpid(), "native_request_id": native, "position": position, "selected_token_id": token,
        "raw_current_model_logprob": score, "forced_replay_sampling_logprob": 0,
        "forced_replay_not_behavior_sampling": True, "prompt_token_count": len(_case["prompt"]),
        "prompt_sha256": runner._grpo_v2_requests[native]["prompt_sha256"],
        "raw_current_score_receipt": raw_path, "raw_current_score_receipt_sha256": source.sha(bridge.OUT / "capture" / raw_path),
        "old_behavior_scores_used_as_current": False})


def install():
    global _manifest, _case
    _manifest, _case = bridge.admission()
    relative = str(Path(__file__).resolve().relative_to(source.ROOT))
    source.require(_manifest["source_sha256"].get(relative) == source.sha(__file__), "Trace witness source changed")
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    original = Sampler.__call__
    source.require(not getattr(original, "_grpo_raw_trace_witness", False), "Duplicate native trace witness install")
    def observed(sampler, logits, batch):
        return observe_native_call(original, sampler, logits, batch)
    observed._grpo_raw_trace_witness = True
    Sampler.__call__ = observed
    ordinary.register = register
    ordinary.capture_postprocess = capture_postprocess
