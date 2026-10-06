"""CPU-tested binding component; no launcher or GPU admission is supplied."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re

from gemma_tiled_efficient_training_v1 import register_training_backend
from learner_suffix_discriminator_v2 import atomic_new_json
from qat_chunked_activations_policy_v1 import ChunkedMLP, chunk_policy_activations, chunked_rotary
from qat_chunked_qv_policy_v1 import ChunkedLoRA, ChunkedQNorm
import replay_v3_first as replay

BACKEND = "gemma_tiled_efficient_training_v1"
LABELS = ("full", "first", "sliding_active", "midpoint")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def facts(policy):
    layers = policy.text_model.layers
    require(policy.config._attn_implementation == BACKEND and len(layers) == 60,
            "Chunked policy selection differs")
    counts = {
        "q": sum(isinstance(l.self_attn.q_proj, ChunkedLoRA) for l in layers),
        "v": sum(isinstance(l.self_attn.v_proj, ChunkedLoRA) for l in layers),
        "q_norm": sum(isinstance(l.self_attn.q_norm, ChunkedQNorm) for l in layers),
        "mlp": sum(isinstance(l.mlp, ChunkedMLP) for l in layers),
    }
    require(counts == {"q": 60, "v": 50, "q_norm": 60, "mlp": 60} and
            policy.lm_head.weight is policy.text_model.embed_tokens.weight and
            all(l.self_attn.q_proj.lora_A.out_features == 32 and
                l.self_attn.q_proj.scaling == 2 for l in layers),
            "Chunked rank32 topology or tied head differs")
    require(all(l.self_attn.forward.__func__.__code__ is type(l.self_attn).forward.__code__ and
                l.self_attn.forward.__func__.__globals__["apply_rotary_pos_emb"] is chunked_rotary and
                type(l.self_attn).forward.__globals__["apply_rotary_pos_emb"] is not chunked_rotary
                for l in layers), "Local rotary binding or installed module globals differ")
    return {"factory": "qat_chunked_activations_policy_v1", "selected_attention_backend": BACKEND,
            "rank": 32, "alpha": 64, "token_chunk": 1024, "module_counts": counts,
            "installed_attention_module_globals_modified": False}


@contextmanager
def bind_policy_factory(resum):
    """Select the new factory before the original replay's FSDP loader runs."""
    original = resum.make_policy
    calls = 0

    def construct(base, *, rank=32, alpha=64, attention_backend="sdpa"):
        nonlocal calls
        require(calls == 0 and rank == 32 and alpha == 64 and attention_backend == "sdpa"
                and base.resolve() == replay.BASE.resolve(),
                "Only one exact original QAT replay construction is permitted")
        policy = original(base, rank=rank, alpha=alpha, attention_backend=attention_backend)
        require(all(p.is_meta for p in policy.parameters()), "Binding must precede weight loading")
        policy.config._attn_implementation = register_training_backend()
        chunk_policy_activations(policy)
        facts(policy)
        calls += 1
        return policy

    resum.make_policy = construct
    try:
        yield
    finally:
        resum.make_policy = original


def require_trace(counts, sequence_length):
    required = 60 * math.ceil(sequence_length / 1024)
    require(counts.get("aten::_scaled_dot_product_efficient_attention", 0) >= required,
            "Actual efficient forward dispatch evidence missing")
    require(not any(count and ("_scaled_dot_product_attention_math" in name or
                              "_scaled_dot_product_flash_attention" in name or
                              "_scaled_dot_product_cudnn_attention" in name)
                    for name, count in counts.items()), "Unexpected attention fallback dispatch")


def make_scorer(original, case, identity, output_dir):
    """Capture exact four-call scores and actual operator counts, without update."""
    pid = os.getpid()
    ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
    require(type(identity.get("rank")) is int and identity["rank"] in range(6) and
            identity.get("gpu_uuid") == replay.UUIDS[identity["rank"]] and
            re.fullmatch(r"[0-9a-f]{32}", identity.get("invocation_id", "")) and
            identity["invocation_id"] == os.environ.get("INVOCATION_ID") and
            re.fullmatch(r"[0-9a-f]{64}", identity.get("manifest_sha256", "")) and
            identity.get("worker_pid") == pid and identity.get("worker_start_ticks") == ticks,
            "Worker identity or manifest binding missing")
    full_ids = case["prompt"] + case["generated"]
    inputs = {"full": (full_ids, case["action_positions"])}
    for label in LABELS[1:]:
        count = replay.PREFIX_ACTION_INDICES[label] + 1
        inputs[label] = (full_ids[:replay.PROMPT_COUNT + count], case["action_positions"][:count])
    call = 0

    def score(policy, ids, positions, resum):
        nonlocal call
        import torch
        from torch.profiler import profile, ProfilerActivity

        require(not torch.is_grad_enabled(), "No-update score requires no-grad context")
        require(call < len(LABELS), "Unexpected extra scoring call")
        label = LABELS[call]
        exact_ids, exact_positions = ids.tolist(), positions.tolist()
        require((exact_ids, exact_positions) == inputs[label], "Exact NATURAL17 scoring order/input differs")
        selected = facts(policy)
        before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            scores = original(policy, ids, positions, resum)
        after = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        counts = {event.key: event.count for event in trace.key_averages()}
        require_trace(counts, len(exact_ids))
        require(before == after and len(scores) == len(exact_positions) and
                all(type(v) in (int, float) and math.isfinite(v) for v in scores),
                "Precision permission changed or finite score vector missing")
        row = {"schema_version": 1, **identity, **selected, "label": label,
            "input_ids_sha256": hashlib.sha256(json.dumps(exact_ids, separators=(",", ":")).encode()).hexdigest(),
            "action_positions": exact_positions, "scores": scores,
            "score_array_sha256": hashlib.sha256(json.dumps(scores, separators=(",", ":")).encode()).hexdigest(),
            "operator_counts": counts, "bf16_reduction_before": before, "bf16_reduction_after": after,
            "legacy_rank_report_backend_field": "math_sdpa; not authoritative for this binding",
            "optimizer_step": False, "backward_measured": False, "target_context_qualified": False}
        atomic_new_json(output_dir / f"chunked_rank_{identity['rank']}_{label}.json", row)
        call += 1
        return scores

    return score
