"""Installed checkpoint saved-input witness on a synthetic 60-layer CPU policy."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[2]


def audit():
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
    import qat_chunked_activations_policy_v1 as candidate
    import qat_full_update as updater

    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    torch.manual_seed(2026093036)
    baseline_path = ROOT / "grpo_workstation_lab/experiments/QATCHUNKEDQVMEMORYCPU2.json"
    baseline = json.loads(baseline_path.read_text())
    for rel, digest in baseline["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    config = Gemma4TextConfig(vocab_size=40, hidden_size=16, intermediate_size=32,
        num_hidden_layers=60, num_kv_shared_layers=0, num_attention_heads=4,
        num_key_value_heads=2, head_dim=4, global_head_dim=8, num_global_key_value_heads=1,
        hidden_size_per_layer_input=0, layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 10,
        sliding_window=1024, use_cache=False, pad_token_id=0, bos_token_id=2, eos_token_id=3,
        final_logit_softcapping=30.)
    with tempfile.TemporaryDirectory() as directory:
        Gemma4Config(text_config=config.to_dict()).save_pretrained(directory)
        policy = candidate.make_chunked_activations_policy(Path(directory))
    config._attn_implementation = "sdpa"
    base = Gemma4TextModel(config).state_dict()
    policy.to_empty(device="cpu")
    policy.lm_head.weight = policy.text_model.embed_tokens.weight
    with torch.no_grad():
        for name, value in policy.state_dict().items():
            if name.endswith(("lora_A.weight", "lora_B.weight")):
                value.normal_(0., .03)
            else:
                key = ("embed_tokens.weight" if name == "lm_head.weight" else
                    name.removeprefix("text_model.").replace(".base_layer.", "."))
                value.copy_(base[key])
        for value in policy.parameters():
            if not value.requires_grad:
                value.data = value.data.to(torch.bfloat16)
    del base
    updater.resum.materialize_nonpersistent_buffers(policy, "cpu")
    policy.train()
    policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def cpu_primitive(q, k, v, **options):
        assert torch.backends.cuda.mem_efficient_sdp_enabled()
        assert not torch.backends.cuda.math_sdp_enabled()
        assert not torch.backends.cuda.flash_sdp_enabled()
        calls.append([q.shape[2], k.shape[2]])
        # This CPU math substitution tests hook reachability, not CUDA dispatch.
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            return original_sdpa(q, k, v, **options)

    witnesses = []
    for length in (65, 129):
        ids = tuple((i % 39) + 1 for i in range(length))
        active = {3, length // 2, length - 1}
        segment = updater.resum.Segment(ids, tuple(i in active for i in range(length)),
            tuple(0. if i in active else None for i in range(length)), 1)
        rollout = updater.resum.Rollout("synthetic", "synthetic", "base", "synthetic", "synthetic",
            "synthetic", "a" * 64, 1, "synthetic", (segment,))
        for mode in ("gpu", "cpu"):
            policy.zero_grad(set_to_none=True)
            layer_inputs, packed, unpacked = [], [], []

            def record(tensor, payload):
                packed.append({"source_storage": tensor.untyped_storage()._cdata,
                    "payload_storage": payload.untyped_storage()._cdata,
                    "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                    "source_device": str(tensor.device), "payload_device": str(payload.device),
                    "storage_bytes": payload.untyped_storage().nbytes(),
                    "reference": weakref.ref(payload)})

            def prehook(layer, args):
                tensor = args[0]
                layer_inputs.append({"layer": layer.layer_idx,
                    "storage": tensor.untyped_storage()._cdata,
                    "shape": list(tensor.shape), "dtype": str(tensor.dtype)})

            handles = [layer.register_forward_pre_hook(prehook) for layer in policy.text_model.layers]
            context = updater.activation_storage_context(mode)
            if mode == "cpu":
                original_pack, original_unpack = context.pack_hook, context.unpack_hook

                def pack(tensor):
                    payload = original_pack(tensor)
                    record(tensor, payload[1])
                    return payload

                def unpack(payload):
                    unpacked.append(str(payload[0]))
                    return original_unpack(payload)

                context.pack_hook, context.unpack_hook = pack, unpack
                hooks = context
            else:
                def pack(tensor):
                    payload = tensor.detach()
                    record(tensor, payload)
                    return payload

                def unpack(payload):
                    unpacked.append(str(payload.device))
                    return payload

                hooks = torch.autograd.graph.saved_tensors_hooks(pack, unpack)
            try:
                call_start = len(calls)
                with patch.object(torch.nn.functional, "scaled_dot_product_attention", cpu_primitive):
                    with context if mode == "gpu" else nullcontext():
                        with hooks:
                            loss = updater.episode_segment_loss(policy, rollout, segment, .7, "cpu")
                    forward_inputs = list(layer_inputs)
                    assert len(forward_inputs) == 60
                    assert all(x["shape"] == [1, length, 16] and x["dtype"] == "torch.bfloat16"
                        for x in forward_inputs)
                    source_ids = {x["storage"] for x in forward_inputs}
                    retained = {}
                    for row in packed:
                        if row["source_storage"] in source_ids and row["reference"]() is not None:
                            retained[row["payload_storage"]] = row["storage_bytes"]
                    assert len(source_ids) == len(retained) == 60
                    retained_bytes = sum(retained.values())
                    assert retained_bytes == 60 * length * 16 * 2
                    packed_before_backward = [{k: v for k, v in row.items() if k != "reference"}
                        for row in packed]
                    # Match the actual updater: exit storage context before backward.
                    (loss * 6).backward()
                updater.assert_frozen_base(policy)
                gradients = [p.grad for p in policy.parameters() if p.requires_grad]
                assert all(g is not None and torch.isfinite(g).all() for g in gradients)
                assert any(bool(g.abs().max() > 0) for g in gradients)
                assert torch.isfinite(loss) and len(unpacked) >= 60
                witnesses.append({"length": length, "mode": mode, "loss": loss.item(),
                    "forward_layer_inputs": forward_inputs, "packed_before_backward": packed_before_backward,
                    "unique_retained_layer_input_storages": len(retained),
                    "retained_layer_input_bytes_before_backward": retained_bytes,
                    "unpack_calls": len(unpacked), "unpacked_original_devices": sorted(set(unpacked)),
                    "primitive_calls_including_recompute": len(calls) - call_start,
                    "layer_prehook_calls_including_recompute": len(layer_inputs),
                    "finite_nonzero_adapter_gradient": True, "frozen_base_gradients_absent": True})
            finally:
                for handle in handles:
                    handle.remove()
    real = json.loads((ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/config.json").read_text())["text_config"]
    assert real["num_hidden_layers"] == 60 and real["hidden_size"] == 5376
    resident = baseline["baseline_cpu_reaudit"]["conditional_bounds"][0]["optimistic_resident_base_bytes_by_rank"]
    budgets = baseline["baseline_cpu_reaudit"]["conditional_bounds"][0]["selected_4090_budgets"]
    mem = dict(row.split(":", 1) for row in Path("/proc/meminfo").read_text().splitlines())
    total_bytes = int(mem["MemTotal"].split()[0]) * 1024
    bounds = []
    for length in (32768, 65536):
        saved = length * real["hidden_size"] * real["num_hidden_layers"] * 2
        bounds.append({"length": length, "retained_layer_input_bf16_bytes_per_rank": saved,
            "default_gpu_lower_bound_gib_by_rank": [(v + saved) / 1024**3 for v in resident],
            "selected_4090_budget_gib": [v["budget_gib"] for v in budgets],
            "simultaneous_six_rank_cpu_offload_bytes": saved * 6,
            "simultaneous_six_rank_cpu_offload_plus_40_gib_reserve": saved * 6 + 40 * 1024**3,
            "offload_plus_reserve_exceeds_physical_ram": saved * 6 + 40 * 1024**3 > total_bytes,
            "gpu_fit_measured": False, "cuda_offload_measured": False})
    paths = {Path(__file__), baseline_path, ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/config.json",
        Path(inspect.getfile(torch.autograd.graph.save_on_cpu)),
        Path(inspect.getfile(torch.utils.checkpoint.checkpoint)), Path(inspect.getfile(Gemma4TextModel)),
        Path(inspect.getfile(updater)), Path(inspect.getfile(updater.resum)), Path(inspect.getfile(candidate))}
    prior = json.loads((ROOT / "grpo_workstation_lab/reports/natural17_chunked_replay_v1_cpu_candidate.json").read_text())
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for rel, digest in prior["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
        sources[rel] = digest
    assert not torch.cuda.is_initialized()
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cpu_checkpoint_hook_witness_and_conditional_training_bounds_no_gpu",
        "seed": 2026093036, "environment": {"torch": torch.__version__, "torch_git": torch.version.git_version,
            "cuda_initialized": False, "host_physical_ram_bytes": total_bytes},
        "real_checkpoint_values_loaded": False, "optimizer_created": False,
        "synthetic_geometry": config.to_dict(), "witnesses": witnesses, "conditional_bounds": bounds,
        "source_sha256": sources,
        "limitations": ["Synthetic 60-layer BF16 CPU base with rank32 FP32 LoRA; no real checkpoint values or FSDP.",
            "CPU math SDPA replaces the efficient CUDA primitive. This is not CUDA numerical/backward qualification.",
            "On CPU save_on_cpu returns the same CPU storage; real D2H copies, GPU release and transfer cost are unmeasured.",
            "Default GPU bounds assume 60 distinct BF16 layer-input storages remain resident on each rank, parameter-only FSDP and the pinned optimistic resident base.",
            "Other saved tensors, live outputs, adapters, optimizer, gathers, workspaces and recompute peaks are omitted.",
            "Six-rank CPU figures apply only when all six ranks simultaneously hold the stated maximum length; they do not establish that such scheduling is required.",
            "A specific default-resident path can be excluded by these conditional bounds; alternate offload/checkpoint/distribution schedules remain unqualified, not disproved."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATCHECKPOINTSTORAGECPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "witnesses": [{k: w[k] for k in ("length", "mode", "unique_retained_layer_input_storages",
            "retained_layer_input_bytes_before_backward", "unpack_calls", "finite_nonzero_adapter_gradient")}
            for w in report["witnesses"]], "bounds": report["conditional_bounds"]}))
