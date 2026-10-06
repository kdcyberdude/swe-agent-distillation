"""Opt-in independent CURRENT head density on the shared ordinary native logits.

One unchanged base policy, one update. Behavior sampler scores stay untouched.
The separate FP32 scorer receives only logits and the actual selected token.
"""
import hashlib
import os
from pathlib import Path
import time

import native_current_density_probe_v1 as source
from fresh_grounded_K6_common_v1 import MODEL_SHA256 as BASE_SHA
import vllm30_v2_capture_tap_v2 as ordinary

BASIS = "shared_native_backbone_independent_current_head"
_manifest = None
_artifact = None
_original_register = ordinary.register
_original_postprocess = ordinary.capture_postprocess


def admission():
    path = Path(os.environ["GRPO_LAB_CURRENT_HEAD_MANIFEST"]).resolve()
    row = source.load(path)
    artifact = path.parent
    source.require(artifact.is_relative_to(source.LAB / "experiments") and path.name == "manifest.json"
        and row["id"] == artifact.name and row["unit"].startswith("grpo-lab-")
        and row["unit"].endswith(".service") and row.get("root_authorized_once") is True
        and os.environ.get("INVOCATION_ID") and row["unit"] in Path("/proc/self/cgroup").read_text()
        and os.environ["GRPO_LAB_CAPTURE_DIR"] == str(artifact / "capture")
        and os.environ["GRPO_LAB_V2_IMPORT_DIR"] == str(artifact / "imports")
        and os.environ["GRPO_LAB_V2_RESIDENT_DIR"] == str(artifact / "resident"),
        "Root-owned ordinary current-head actor scope required")
    source.require(row["current_head_capture"] == {
        "enabled": True, "density_basis": BASIS, "policy_version": "base",
        "policy_alias": source.MODEL, "policy_checkpoint": row["current_head_capture"]["policy_checkpoint"],
        "base_checkpoint_sha256": BASE_SHA,
        "single_update_only": True, "combined_token_ceiling": 32768},
        "Independent current-head base-only one-step contract required")
    source.require(isinstance(row["current_head_capture"]["policy_checkpoint"], str)
        and bool(row["current_head_capture"]["policy_checkpoint"]), "Exact root-selected base policy identifier required")
    sampler = source.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py"
    for pinned in (Path(__file__).resolve(), Path(ordinary.__file__).resolve(), sampler):
        source.require(row["source_sha256"].get(str(pinned.relative_to(source.ROOT))) == source.sha(pinned),
            "Independent current-head source pin changed")
    return row, artifact


def independent_logprob(logits, token):
    """A distinct FP32 selected-head reduction, with no sampler-score input."""
    import torch
    source.require(logits.ndim == 1 and type(token) is int and 0 <= token < logits.numel(),
        "One full raw vocabulary row and actual token required")
    with torch.no_grad():
        row = logits.detach().float()
        value = row[token] - torch.logsumexp(row, dim=0)
    source.require(bool(torch.isfinite(value)) and float(value.item()) <= 0,
        "Independent FP32 current head density must be finite")
    return float(value.item())


def raw_bytes(row):
    import torch
    return row.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def register(runner, request):
    result = _original_register(runner, request)
    if ordinary.classify_request(request):
        return result
    source.require(runner.sampler.trace_replay_state is None and runner.sampler.logprobs_mode == "raw_logprobs",
        "Trace or processed distribution cannot be current ordinary behavior")
    if not hasattr(runner.sampler, "_grpo_current_head_requests"):
        runner.sampler._grpo_current_head_requests = {}
    source.require(request.req_id not in runner.sampler._grpo_current_head_requests,
        "Current-head native request reuse forbidden")
    runner.sampler._grpo_current_head_requests[request.req_id] = dict(runner._grpo_v2_requests[request.req_id])
    return result


def observe_native_call(original, sampler, logits, batch):
    active = getattr(sampler, "_grpo_current_head_requests", {})
    if not any(native in active for native in batch.req_ids):
        return original(sampler, logits, batch)  # Explicit unregistered internal warmup.
    source.require(batch.num_draft_tokens == 0 and logits.ndim == 2 and len(logits) == len(batch.req_ids)
        and sampler.trace_replay_state is None and sampler.logprobs_mode == "raw_logprobs",
        "Only ordinary one-logit-per-request synchronous current head capture admitted")
    predictions = batch.positions[batch.logits_indices].tolist()
    source.require(len(predictions) == len(batch.req_ids), "Actual prediction row layout changed")
    prepared = []
    for row, native in enumerate(batch.req_ids):
        source.require(native in active, "Mixed warmup/external current-head batch forbidden")
        witness = active[native]
        slot = int(batch.idx_mapping_np[row])
        prompt = witness["prompt_token_count"]
        if predictions[row] < prompt - 1:
            prepared.append(None)  # Explicit partial-prefill; no action density.
            continue
        position = int(sampler.req_states.total_len.gpu[slot].item()) - int(sampler.req_states.prompt_len.gpu[slot].item())
        source.require(position >= 0 and predictions[row] == prompt + position - 1
            and not bool(sampler.needs_logits_processing[slot])
            and not bool(sampler.penalties_state.use_penalty[slot]) and prompt + position + 1 <= 32768,
            "Raw current autoregressive position/distribution differs")
        prepared.append((native, position, witness, raw_bytes(logits[row])))
    output = original(sampler, logits, batch)
    counts = output.num_sampled.tolist()
    source.require(len(counts) == len(prepared), "Current sampled row count changed")
    if not hasattr(sampler, "_grpo_current_head_pending"):
        sampler._grpo_current_head_pending = {}
    for row, entry in enumerate(prepared):
        if entry is None:
            source.require(counts[row] == 0, "Partial-prefill unexpectedly committed an action")
            continue
        native, position, witness, before = entry
        source.require(counts[row] == 1 and output.num_rejected.tolist()[row] == 0,
            "Exactly one non-speculative current token required")
        token = int(output.sampled_token_ids[row][0].item())
        after = raw_bytes(logits[row])
        source.require(before == after, "Current raw logits changed during ordinary sampling")
        current = independent_logprob(logits[row], token)
        record = {"kind": "independently_recomputed_native_current_head", "pid": os.getpid(),
            "invocation_id": os.environ["INVOCATION_ID"], "native_request_id": native,
            "position": position, "prediction_position": predictions[row], "selected_token_id": token,
            "prompt_sha256": witness["prompt_sha256"], "prompt_token_count": witness["prompt_token_count"],
            "current_native_logprob": current, "density_basis": BASIS,
            "independent_scoring": "FP32 selected_logit minus torch.logsumexp(full raw vocabulary)",
            "sampler_logprobs_read_as_current": False, "HTTP_behavior_read_as_current": False,
            "forced_sampling_logprobs_used_as_current": False, "trace_replay_enabled": False,
            "raw_logits_shape": list(logits[row].shape), "raw_logits_dtype": str(logits.dtype),
            "raw_logits_sha256_before": hashlib.sha256(before).hexdigest(),
            "raw_logits_sha256_after": hashlib.sha256(after).hexdigest(), "raw_logits_bytes_unchanged": True,
            "policy_version": "base", "policy_checkpoint": _manifest["current_head_capture"]["policy_checkpoint"],
            "base_checkpoint_sha256": BASE_SHA,
            "actor_manifest_sha256": source.sha(_artifact / "manifest.json"),
            "policy_unchanged_single_update_required": True, "time_ns": time.time_ns()}
        path = ordinary._write("current-head-raw", native, position, record)
        key = (native, position)
        source.require(key not in sampler._grpo_current_head_pending, "Duplicate current head action")
        sampler._grpo_current_head_pending[key] = (path, record)
    return output


def capture_postprocess(runner, batch, async_output, grammar):
    result = _original_postprocess(runner, batch, async_output, grammar)
    if any(ordinary.require_known_warmup_id(native, getattr(runner, "_grpo_v2_warmup_ids", set()))
        for native in batch.req_ids):
        return result
    # The unchanged ordinary observer has already checked no async/speculation,
    # effective neutral controls, raw behavior, actual token append and positions.
    counts = async_output.num_sampled_tokens_np.tolist()
    for row, (native, count) in enumerate(zip(batch.req_ids, counts, strict=True)):
        if count == 0:
            continue
        slot = int(batch.idx_mapping_np[row])
        length = int(runner.req_states.total_len.gpu[slot].item())
        prompt = int(runner.req_states.prompt_len.np[slot])
        position = length - prompt - 1
        key = (native, position)
        path, raw = runner.sampler._grpo_current_head_pending.pop(key)
        token = int(async_output.sampled_token_ids[row][0])
        source.require(count == 1 and raw["selected_token_id"] == token
            and int(runner.req_states.all_token_ids.gpu[slot, length - 1].item()) == token
            and raw["prompt_token_count"] == prompt, "Independent current head token was not actually committed")
        ordinary._write("current-head-worker", native, position, {**raw,
            "kind": "actual_committed_independent_current_head", "time_ns": time.time_ns(),
            "raw_current_receipt": path, "raw_current_receipt_sha256": source.sha(_artifact / "capture" / path)})
    return result


def install():
    global _manifest, _artifact
    _manifest, _artifact = admission()
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    original = Sampler.__call__
    source.require(not getattr(original, "_grpo_independent_current_head", False)
        and not getattr(original, "_grpo_raw_trace_witness", False), "Conflicting current head observer install")
    def observed(sampler, logits, batch):
        return observe_native_call(original, sampler, logits, batch)
    observed._grpo_independent_current_head = True
    Sampler.__call__ = observed
    ordinary.register = register
    ordinary.capture_postprocess = capture_postprocess
    source.save(_artifact / "imports" / f"current-head-{os.getpid()}.json", {
        "kind": "actual_opt_in_independent_current_head_install", "pid": os.getpid(),
        "invocation_id": os.environ["INVOCATION_ID"], "density_basis": BASIS,
        "manifest_sha256": source.sha(_artifact / "manifest.json"), "source_sha256": _manifest["source_sha256"],
        "policy_unchanged_single_update_required": True, "trace_replay_enabled": False})
