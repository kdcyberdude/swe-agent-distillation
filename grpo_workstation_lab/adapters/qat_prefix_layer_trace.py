"""No-update six-rank QAT shared-prefix hidden-state trace under math SDPA."""

import argparse
import json
import os
from pathlib import Path
import resource
import sys

from live_parity_replay import validate_capture
from qat_full_update import verify_rank_device_identity
from qat_policy_parity import sha256
from qat_prefix_invariance import (
    CAPTURE, CAPTURE_SHA256, EXTENDED_LENGTH, FROZEN, FROZEN_SHA256,
    PREFIX_LENGTH, prefix_pair,
)
from qat_train import BASE, ROOT, init_qat_fsdp2_policy


def stage_names(layer_count=60):
    names = ["embedding", "layer_00.input_layernorm", "layer_00.attention",
             "layer_00.post_attention_layernorm", "layer_00.pre_feedforward_layernorm",
             "layer_00.mlp", "layer_00.post_feedforward_layernorm"]
    names.extend(f"layer_{index:02d}.output" for index in range(layer_count))
    names.append("final_norm")
    return names


def shared_states(output, expected_length):
    import torch

    value = output[0] if isinstance(output, tuple) else output
    if (not isinstance(value, torch.Tensor) or value.ndim != 3
            or value.shape[0] != 1 or value.shape[1] != expected_length
            or value.dtype != torch.bfloat16):
        raise ValueError("Expected batch-one BF16 hidden states at the full input length")
    return value.detach()[0, :PREFIX_LENGTH, :].to("cpu", copy=True).contiguous()


def difference_metrics(short, extended):
    import torch

    if short.shape != extended.shape or short.ndim != 2 or short.shape[0] != PREFIX_LENGTH:
        raise ValueError("Shared hidden-state shapes differ")
    if short.dtype != torch.bfloat16 or extended.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 hidden states")
    delta = (extended.float() - short.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite hidden-state difference")
    per_position = delta.amax(dim=1)
    nonzero = torch.nonzero(per_position > 0).flatten()
    maximum = delta.max().item()
    return {"max_abs_bf16": maximum, "mean_abs_bf16": delta.mean().item(),
            "first_divergent_position_0based": int(nonzero[0]) if len(nonzero) else None,
            "max_position_0based": int(torch.argmax(per_position)) if maximum else None}


MASK_SAMPLE_POSITIONS = (694, 938, 944)


def mask_snapshot(mask, position_ids, sequence_length):
    import torch

    result = {"mask_type": type(mask).__name__,
              "mask_shape": list(mask.shape) if isinstance(mask, torch.Tensor) else None,
              "mask_dtype": str(mask.dtype) if isinstance(mask, torch.Tensor) else None,
              "positions": []}
    for position in MASK_SAMPLE_POSITIONS:
        row = {"query_position_0based": position,
               "position_id": int(position_ids[0, position]) if position_ids is not None else None}
        if isinstance(mask, torch.Tensor) and mask.ndim == 4 and mask.shape[-2:] == (sequence_length, sequence_length):
            values = mask[0, 0, position, :].detach().cpu()
            if values.dtype == torch.bool:
                allowed = values
            elif values.is_floating_point():
                allowed = values == 0
            else:
                allowed = None
            if allowed is not None:
                keys = torch.nonzero(allowed).flatten()
                row.update({"allowed_key_count": len(keys),
                            "first_allowed_key_0based": int(keys[0]) if len(keys) else None,
                            "last_allowed_key_0based": int(keys[-1]) if len(keys) else None,
                            "future_allowed_key_count": int((keys > position).sum())})
            else:
                row["allowed_keys_unavailable_reason"] = "unsupported mask dtype"
        else:
            row["allowed_keys_unavailable_reason"] = "mask absent or unsupported shape"
        result["positions"].append(row)
    return result


def install_hooks(policy, receive, receive_layer0_mask=None):
    hooks = []

    def capture(name):
        def hook(_module, _inputs, output):
            receive(name, output)
        return hook

    hooks.append(policy.text_model.embed_tokens.register_forward_hook(capture("embedding")))
    first = policy.text_model.layers[0]
    if receive_layer0_mask is not None:
        def before_first(_module, _args, kwargs):
            receive_layer0_mask(kwargs.get("attention_mask"), kwargs.get("position_ids"))
        hooks.append(first.register_forward_pre_hook(before_first, with_kwargs=True))
    for name, module in (
        ("input_layernorm", first.input_layernorm),
        ("attention", first.self_attn),
        ("post_attention_layernorm", first.post_attention_layernorm),
        ("pre_feedforward_layernorm", first.pre_feedforward_layernorm),
        ("mlp", first.mlp),
        ("post_feedforward_layernorm", first.post_feedforward_layernorm),
    ):
        hooks.append(module.register_forward_hook(capture(f"layer_00.{name}")))
    for index, layer in enumerate(policy.text_model.layers):
        hooks.append(layer.register_forward_hook(capture(f"layer_{index:02d}.output")))
    hooks.append(policy.text_model.norm.register_forward_hook(capture("final_norm")))
    return hooks


def trace_pair(policy, short_ids, extended_ids):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    names = stage_names(len(policy.text_model.layers))
    baseline = {}
    metrics = []
    seen = []
    masks = {}
    current = "short"
    expected_length = PREFIX_LENGTH

    def receive(name, output):
        if name != names[len(seen)]:
            raise RuntimeError(f"Unexpected or reordered stage: {name}")
        seen.append(name)
        states = shared_states(output, expected_length)
        if current == "short":
            baseline[name] = states
        else:
            metrics.append({"name": name, **difference_metrics(baseline.pop(name), states)})

    def receive_mask(mask, position_ids):
        if current in masks:
            raise RuntimeError("Duplicate layer-0 mask capture")
        masks[current] = mask_snapshot(mask, position_ids, expected_length)

    hooks = install_hooks(policy, receive, receive_mask)
    try:
        with torch.no_grad(), sdpa_kernel(backends=[SDPBackend.MATH]):
            for current, ids, expected_length in (
                ("short", short_ids, PREFIX_LENGTH),
                ("extended", extended_ids, EXTENDED_LENGTH),
            ):
                seen.clear()
                hidden = policy(ids.unsqueeze(0))
                if seen != names:
                    raise RuntimeError("Missing hidden-state stage")
                del hidden
        if baseline or len(metrics) != len(names) or set(masks) != {"short", "extended"}:
            raise RuntimeError("Incomplete paired hidden-state trace")
        return metrics, masks
    finally:
        for hook in hooks:
            hook.remove()


def run(args):
    if (os.environ.get("QAT_LAB_GPU_LEASE") != "1"
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5"):
        raise RuntimeError("Parent six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available() or torch.cuda.device_count() != 6:
        raise RuntimeError("Exactly six visible CUDA devices required")
    rank = int(os.environ["LOCAL_RANK"])
    identity = verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 6:
            raise RuntimeError("Exactly six ranks required")
        bundle = [None]
        if rank == 0:
            try:
                if not args.output_dir.is_dir():
                    raise ValueError("Output directory must already exist")
                if any((args.output_dir / f"rank_{index}.json").exists() for index in range(6)):
                    raise FileExistsError("Layer trace result already exists")
                if sha256(FROZEN) != FROZEN_SHA256 or sha256(CAPTURE) != CAPTURE_SHA256:
                    raise ValueError("Frozen case or live capture bytes changed")
                capture, _ = validate_capture(CAPTURE)
                short, extended = prefix_pair(json.loads(FROZEN.read_text()), capture)
                bundle[0] = {"short": short, "extended": extended}
            except Exception as exc:
                bundle[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(bundle, src=0)
        if "error" in bundle[0]:
            raise ValueError(bundle[0]["error"])
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum

        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        if len(policy.text_model.layers) != 60 or policy.config._attn_implementation != "sdpa":
            raise ValueError("Expected 60-layer SDPA policy")
        short_ids = torch.tensor(bundle[0]["short"], dtype=torch.long, device="cuda")
        extended_ids = torch.tensor(bundle[0]["extended"], dtype=torch.long, device="cuda")
        stages, masks = trace_pair(policy, short_ids, extended_ids)
        report = {
            "schema_version": 1, "rank_identity": identity,
            "source_model": BASE.name, "policy": "base + zero rank-32 LoRA",
            "attention_backend": "sdpa", "sdpa_kernel_requested": "math",
            "frozen_cases_sha256": FROZEN_SHA256, "capture_sha256": CAPTURE_SHA256,
            "sequence_lengths": [PREFIX_LENGTH, EXTENDED_LENGTH],
            "shared_prefix_positions_0based_inclusive": [0, PREFIX_LENGTH - 1],
            "difference_definition": "abs(extended BF16 hidden cast to FP32 - short BF16 hidden cast to FP32)",
            "first_divergent_stage": next((row["name"] for row in stages if row["max_abs_bf16"]), None),
            "stages": stages, "layer_0_mask_and_position_samples": masks,
            "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
            "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30,
            "optimizer_step": False, "qualified_for_optimizer": False,
        }
        with (args.output_dir / f"rank_{rank}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
