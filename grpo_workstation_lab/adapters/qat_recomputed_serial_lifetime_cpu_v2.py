"""Versioned CPU lifetime fixture with captured BF16 policy log probabilities."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

import qat_bf16_recomputed_policy_v1 as bf16
import qat_chunked_activations_policy_v1 as activations
import qat_chunked_qv_policy_v1 as chunks
import qat_recomputed_mlp_policy_v1 as mlp
import qat_recomputed_qv_norm_policy_v1 as nested
import qat_recomputed_serial_update_v1 as entry
from qat_serial_segment_schedule_v1 import serialized_segment_schedule

ROOT = entry.ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest["id"] == "SERIALBF16LIFETIMECPU2"
    assert manifest["resource_request"]["physical_gpu_indices"] == []
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["QAT_LAB_GPU_LEASE"] == "0"
    assert os.environ.get("INVOCATION_ID") and not torch.cuda.is_initialized()
    pins = manifest["source_sha256"]
    assert all(sha(ROOT / name) == digest for name, digest in pins.items())
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(2026100101)
    config = Gemma4TextConfig(vocab_size=40, hidden_size=16, intermediate_size=32,
        num_hidden_layers=60, num_kv_shared_layers=0, num_attention_heads=4,
        num_key_value_heads=2, head_dim=4, global_head_dim=8, num_global_key_value_heads=1,
        hidden_size_per_layer_input=0, layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 10,
        sliding_window=1024, use_cache=False, pad_token_id=0, bos_token_id=2, eos_token_id=3,
        final_logit_softcapping=30.)
    with tempfile.TemporaryDirectory() as directory:
        Gemma4Config(text_config=config.to_dict()).save_pretrained(directory)
        policy = bf16.select_bf16_adapters(nested.make_recomputed_qv_norm_policy(Path(directory)))
    assert all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters())
    config._attn_implementation = "sdpa"
    source = Gemma4TextModel(config).state_dict()
    policy.to_empty(device="cpu")
    policy.lm_head.weight = policy.text_model.embed_tokens.weight
    with torch.no_grad():
        for name, value in policy.state_dict().items():
            if name.endswith(("lora_A.weight", "lora_B.weight")):
                value.normal_(0., .03)
            else:
                key = ("embed_tokens.weight" if name == "lm_head.weight" else
                       name.removeprefix("text_model.").replace(".base_layer.", "."))
                value.copy_(source[key])
    del source
    entry.old.resum.materialize_nonpersistent_buffers(policy, "cpu")
    policy.train()
    policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameter_ids = {name: id(p) for name, p in policy.named_parameters()}
    counts = {"q": sum(type(l.self_attn.q_proj) is nested.RecomputedLoRA for l in policy.text_model.layers),
              "v": sum(type(l.self_attn.v_proj) is nested.RecomputedLoRA for l in policy.text_model.layers),
              "q_norm": sum(type(l.self_attn.q_norm) is nested.RecomputedQNorm for l in policy.text_model.layers),
              "mlp": sum(type(l.mlp) is mlp.RecomputedMLP for l in policy.text_model.layers)}
    assert counts == {"q": 60, "v": 60, "q_norm": 60, "mlp": 60}
    original_sdpa, original_backward = torch.nn.functional.scaled_dot_product_attention, torch.Tensor.backward

    def cpu_primitive(q, k, v, **options):
        assert torch.backends.cuda.mem_efficient_sdp_enabled() and not torch.backends.cuda.math_sdp_enabled()
        assert not torch.backends.cuda.flash_sdp_enabled()
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            return original_sdpa(q, k, v, **options)

    rollouts = []
    for rank, length in enumerate((65, 17, 129, 17, 65, 129)):
        active = {3, length // 2, length - 1}
        ids = torch.tensor([i % 39 + 1 for i in range(length)])
        positions = torch.tensor(sorted(active))
        # V1's arbitrary old=-4 could fully clip a real term. Capture the same
        # synthetic CPU policy here, so a real term starts at ratio one.
        with torch.no_grad(), patch.object(torch.nn.functional, "scaled_dot_product_attention", cpu_primitive):
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            scores = entry.old.resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                chunk_size=128, softcap=policy.config.final_logit_softcapping)
        lookup = dict(zip(positions.tolist(), scores.tolist()))
        segment = entry.old.resum.Segment(tuple(ids.tolist()),
            tuple(i in active for i in range(length)), tuple(lookup.get(i) for i in range(length)), 1)
        del hidden, scores, ids, positions
        rollouts.append(entry.old.resum.Rollout("synthetic", f"synthetic_{rank}", "base", "synthetic",
            "synthetic", "synthetic", "a" * 64, rank % 2, "synthetic", (segment,)))
    advantages = entry.old.resum.rollout_advantages(rollouts)
    rows, current_refs, before = [], [], []

    def observe(layer, args):
        if len(current_refs) < 60:
            current_refs.append({"layer": layer.layer_idx,
                "storage_id": args[0].untyped_storage()._cdata,
                "bytes": args[0].untyped_storage().nbytes(),
                "reference": StorageWeakRef(args[0].untyped_storage())})

    def measured_backward(loss, *positional, **keywords):
        assert sys._getframe(1).f_code is entry.backward_segment.__code__
        assert len(current_refs) == 60 and len({row["storage_id"] for row in current_refs}) == 60
        assert all(not row["reference"].expired() for row in current_refs)
        before.append(sum(row["bytes"] for row in current_refs))
        return original_backward(loss, *positional, **keywords)

    handles = [layer.register_forward_pre_hook(observe) for layer in policy.text_model.layers]
    try:
        with patch.object(torch.nn.functional, "scaled_dot_product_attention", cpu_primitive), \
                patch.object(torch.Tensor, "backward", measured_backward), \
                patch.object(activations, "TOKEN_CHUNK", 17), patch.object(chunks, "TOKEN_CHUNK", 17):
            for rank in range(6):
                schedule = serialized_segment_schedule(rollouts, advantages, rank=rank, world_size=6)
                for round_index, (rollout, segment, advantage, real) in enumerate(schedule):
                    policy.zero_grad(set_to_none=True)
                    current_refs.clear()
                    before.clear()
                    scalar = entry.backward_segment(policy, rollout, segment, advantage, "cpu")
                    expired = all(row["reference"].expired() for row in current_refs)
                    assert expired and before == [60 * len(segment.input_ids) * 16 * 2]
                    gradients = [p.grad for p in policy.parameters() if p.requires_grad]
                    assert all(g is not None and g.dtype == torch.bfloat16 and torch.isfinite(g).all() for g in gradients)
                    nonzero = any(bool(g.abs().max() > 0) for g in gradients)
                    assert nonzero is real
                    entry.old.assert_frozen_base(policy)
                    assert parameter_ids == {name: id(p) for name, p in policy.named_parameters()}
                    rows.append({"simulated_rank": rank, "round": round_index,
                        "length": len(segment.input_ids), "real": real, "loss": scalar,
                        "saved_input_storages_before_backward": 60, "saved_input_bytes_before_backward": before[0],
                        "live_saved_input_storages_after_helper_return": 0, "forced_gc": False,
                        "policy_parameters_still_retained": True, "all_adapter_gradients_finite_bf16": True,
                        "at_least_one_nonzero_adapter_gradient": nonzero, "frozen_base_gradients_absent": True})
    finally:
        for handle in handles:
            handle.remove()
    assert torch.nn.functional.scaled_dot_product_attention is original_sdpa
    assert torch.Tensor.backward is original_backward
    assert all(sha(ROOT / name) == digest for name, digest in pins.items())
    assert not torch.cuda.is_initialized()
    result = {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cpu_60layer_bf16_scoped_lifetime_pass_full_gpu_training_unqualified",
        "pid": os.getpid(), "start_ticks": int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
        "invocation_id": os.environ["INVOCATION_ID"], "cgroup": Path("/proc/self/cgroup").read_text().strip(),
        "manifest_sha256": sha(args.manifest), "source_sha256": pins,
        "synthetic_nested_module_counts": counts, "rows": rows, "real_segments": 6, "padding_segments": 30,
        "synthetic_behavior_logprobs": [list(s.old_logprobs) for r in rollouts for s in r.segments],
        "behavior_logprob_scope": "Direct no-grad CPU policy at identical BF16 weights; synthetic",
        "elapsed_seconds": time.monotonic() - started, "actual_processes": 1,
        "collective_backend": None, "optimizer_steps": 0, "real_checkpoint_values_loaded": False,
        "cuda_initialized": False, "limitations": [
            "One CPU process replays six serialized schedules sequentially with one retained policy; no six-worker/FSDP/NCCL qualification.",
            "Synthetic60-layer H16/I32/V40/noKVsharing/60v projections rather than realH5376/50v; real QAT weights are not loaded.",
            "Actual BF16 base/adapter/gradient and CPU save_on_cpu aliases are exercised; efficient CUDA is replaced by CPU math.",
            "Native StorageImpl ownership expiration is not host RSS/allocator-cache/D2H/GPU memory evidence.",
            "Short lengths2/17/65/129 and per-segment zero_grad isolate lifetime; this does not qualify 32768/65536 or distributed gradient accumulation."]}
    path = Path(manifest["resource_request"]["artifact_root"]) / "result.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "cases": len(rows), "real": 6, "padding": 30,
                      "all_saved_inputs_expired_after_scoped_helper": True,
                      "elapsed_seconds": result["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
