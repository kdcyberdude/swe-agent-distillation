"""Leased, staged SDPA/Flex forward and LoRA backward comparison on QAT FSDP2."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

from qat_backward_probe import gradient_audit, stage
from qat_load_probe import host_headroom_gib, require_lease, source_digest, verify_rank_gpu
from qat_train import BASE, ROOT, init_qat_fsdp2_policy


LENGTHS = {"small": 8, "boundary": 1025, "long": 2048}
DEADLINE_SECONDS = 1800
RELATIVE_L2_LIMIT = 0.05
COSINE_MINIMUM = 0.995


def validate_args(args):
    if args.mode not in LENGTHS:
        raise ValueError("mode must be small, boundary, or long")
    if args.base.resolve() != BASE.resolve():
        raise ValueError("Only the exact local QAT checkpoint is permitted")
    if args.max_seconds < 1 or args.max_seconds > DEADLINE_SECONDS:
        raise ValueError("max-seconds must be within 1..1800")
    if args.mode == "long" and not args.allow_long:
        raise ValueError("Long mode requires --allow-long after boundary review")


def selected_positions(length):
    return (length - 2, length - 1)


def mask_contract(config):
    types = list(config.layer_types)
    if (len(types) != 60 or types.count("sliding_attention") != 50 or
            types.count("full_attention") != 10 or config.sliding_window != 1024):
        raise RuntimeError("Unexpected Gemma 4 attention topology or sliding window")
    return {"sliding_layers": 50, "full_layers": 10, "sliding_window": 1024,
            "input_mask": "explicit all-ones 2D; Gemma4TextModel creates causal/full and sliding masks"}


def check_backend_mask(mask, backend, layer_type, length):
    """Validate the actual per-layer mask delivered by Transformers."""
    from torch import Tensor

    if layer_type == "sliding_attention" and length > 1024 and mask is None:
        raise RuntimeError("Sliding layer lost its boundary mask")
    if mask is not None:
        expected = "BlockMask" if backend == "flex_attention" else "Tensor"
        if expected == "BlockMask" and type(mask).__name__ != expected:
            raise RuntimeError(f"Expected Flex {expected}, got {type(mask).__name__}")
        if expected == "Tensor" and not isinstance(mask, Tensor):
            raise RuntimeError(f"Expected SDPA tensor mask, got {type(mask).__name__}")


def check_deadline(started, limit):
    if time.monotonic() - started >= limit:
        raise TimeoutError("Attention probe exceeded its internal time limit")


def configure_gradient_checkpointing(policy, *, disabled):
    if not disabled:
        policy.text_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    return not disabled


def run(args):
    validate_args(args)
    require_lease(args.base)
    import torch
    import torch.distributed as dist
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.cuda.is_available() or torch.cuda.device_count() != 6:
        raise RuntimeError("Expected exactly six visible CUDA devices")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    started = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        if dist.get_world_size() != 6:
            raise RuntimeError("Expected six process-group ranks")

        def preflight():
            identity = verify_rank_gpu(rank)
            digest = source_digest(args.base)
            host = host_headroom_gib()
            gpu, _ = torch.cuda.mem_get_info(rank)
            if host < 80 or gpu / 2**30 < 18:
                raise RuntimeError(f"Insufficient pre-load headroom: host {host:.2f}, GPU {gpu/2**30:.2f} GiB")
            return {"gpu_identity": identity, "source_sha256_from_manifest_unverified": digest,
                    "host_available_gib": host, "gpu_free_gib": gpu / 2**30}

        before = stage("preflight", preflight)
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum
        policy = stage("meta construction", lambda: resum.make_policy(
            args.base, rank=32, alpha=64, attention_backend="sdpa"))
        policy, _ = stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))
        free_after_load, _ = torch.cuda.mem_get_info(rank)
        if free_after_load / 2**30 < 5:
            raise RuntimeError(f"Only {free_after_load/2**30:.2f} GiB free after load")
        contract = mask_contract(policy.config)
        if policy.config.final_logit_softcapping != 30.0:
            raise RuntimeError("Expected softcap 30")
        policy.train()
        gradient_checkpointing = configure_gradient_checkpointing(
            policy, disabled=args.no_gradient_checkpointing)
        length = LENGTHS[args.mode]
        device = torch.device("cuda", rank)
        ids = torch.arange(length, device=device, dtype=torch.long) % (policy.config.vocab_size - 1) + 1
        ids[0] = policy.config.bos_token_id
        input_mask = torch.ones((1, length), device=device, dtype=torch.long)
        positions = torch.tensor(selected_positions(length), device=device)
        records = {}
        reference = None
        for backend in ("sdpa", "flex_attention"):
            check_deadline(started, args.max_seconds)

            def one_pass():
                nonlocal reference
                policy.config._attn_implementation = backend
                if policy.text_model.config is not policy.config:
                    raise RuntimeError("Model and policy attention configs differ")
                for param in policy.parameters():
                    param.grad = None
                seen = []
                handles = []
                for index, layer in enumerate(policy.text_model.layers):
                    def capture(_module, _inputs, kwargs, *, index=index):
                        kind = policy.config.layer_types[index]
                        check_backend_mask(kwargs.get("attention_mask"), backend, kind, length)
                        seen.append(index)
                    handles.append(layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True))
                torch.cuda.reset_peak_memory_stats(rank)
                torch.cuda.synchronize(rank)
                tick = time.monotonic()
                try:
                    options = ({"kernel_options": resum.FLEX_KERNEL_OPTIONS}
                               if backend == "flex_attention" else {})
                    context = sdpa_kernel(backends=[SDPBackend.MATH]) if backend == "sdpa" else __import__("contextlib").nullcontext()
                    with context:
                        hidden = policy.text_model(input_ids=ids.unsqueeze(0), attention_mask=input_mask,
                                                   use_cache=False, **options).last_hidden_state.squeeze(0)
                        if seen != list(range(60)):
                            raise RuntimeError("Incomplete or reordered attention masks")
                        if not bool(torch.isfinite(hidden).all().item()):
                            raise RuntimeError("Nonfinite hidden states")
                        torch.cuda.synchronize(rank)
                        forward_seconds = time.monotonic() - tick
                        selected = resum.selected_logprobs(
                            hidden, policy.lm_head, ids, positions, chunk_size=1,
                            softcap=policy.config.final_logit_softcapping)
                        if not bool(torch.isfinite(selected).all().item()):
                            raise RuntimeError("Nonfinite selected-token log probability")
                        loss = -selected.float().mean()
                        loss.backward()
                    torch.cuda.synchronize(rank)
                    backward_seconds = time.monotonic() - tick - forward_seconds
                    audit = gradient_audit(policy)
                    values = hidden.index_select(0, positions - 1).detach().float().cpu()
                    gradients = {}
                    for index in (0, 5, 58, 59):
                        for projection in ("q_proj", "v_proj"):
                            module = getattr(policy.text_model.layers[index].self_attn, projection)
                            if not hasattr(module, "lora_B"):
                                continue
                            param = module.lora_B.weight
                            shard = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
                            gradients[f"{index}.{projection}"] = shard.detach().float().cpu().clone()
                    current = {"hidden": values, "selected_logprobs": selected.detach().float().cpu(),
                               "gradients": gradients}
                    parity = None
                    if reference is not None:
                        parity = {"hidden": resum.parity_metrics(current["hidden"], reference["hidden"]),
                                  "selected_logprobs": resum.parity_metrics(
                                      current["selected_logprobs"], reference["selected_logprobs"]),
                                  "lora_B_gradient_local_shards": {
                                      name: resum.parity_metrics(value, reference["gradients"][name])
                                      for name, value in gradients.items()}}
                        if any(m["relative_l2"] > RELATIVE_L2_LIMIT or m["cosine"] < COSINE_MINIMUM
                               for m in [parity["hidden"], parity["selected_logprobs"],
                                         *parity["lora_B_gradient_local_shards"].values()]):
                            raise RuntimeError(f"{backend} parity failed: {parity}")
                    reference = current
                    free, _ = torch.cuda.mem_get_info(rank)
                    if free / 2**30 < 2 or host_headroom_gib() < 40:
                        raise RuntimeError("Post-pass memory reserve exhausted")
                    return {"backend": backend, "forward_seconds": forward_seconds,
                            "backward_seconds": backward_seconds, "loss": loss.detach().float().item(),
                            "gradient_audit": audit, "parity_to_sdpa": parity,
                            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(rank) / 2**30,
                            "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
                            "gpu_free_after_gib": free / 2**30,
                            "host_available_after_gib": host_headroom_gib()}
                finally:
                    for handle in handles:
                        handle.remove()

            records[backend] = stage(backend + " forward/backward", one_pass)
            print(json.dumps({"event": "qat_attention_pass", "rank": rank,
                              "mode": args.mode, "gradient_checkpointing": gradient_checkpointing,
                              **records[backend]}, sort_keys=True), flush=True)
            check_deadline(started, args.max_seconds)
        return {"event": "qat_attention_probe", "status": "pass", "rank": rank,
                "mode": args.mode, "sequence_tokens": length, "attention_mask_contract": contract,
                "gradient_checkpointing": gradient_checkpointing,
                "source": before, "passes": records, "flex_kernel_options": resum.FLEX_KERNEL_OPTIONS,
                "parity_limits": {"relative_l2": RELATIVE_L2_LIMIT, "cosine": COSINE_MINIMUM},
                "elapsed_seconds": time.monotonic() - started,
                "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30,
                "optimizer_step": False, "full_65536_qualified": False}
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--mode", choices=tuple(LENGTHS), default="small")
    parser.add_argument("--max-seconds", type=int, default=DEADLINE_SECONDS)
    parser.add_argument("--allow-long", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true",
                        help="diagnostic control matching Q0B's uncheckpointed text model")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), sort_keys=True), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "qat_attention_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "mode": args.mode,
                          "gradient_checkpointing": not args.no_gradient_checkpointing,
                          "error": str(exc), "traceback": traceback.format_exc(limit=8)}), flush=True)
        raise


if __name__ == "__main__":
    main()
