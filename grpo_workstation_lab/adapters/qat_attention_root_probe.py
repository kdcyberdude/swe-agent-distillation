"""Leased one-pass Q0A8R root-policy forward/backward diagnostic; no update."""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
import traceback

from qat_backward_probe import gradient_audit, stage
from qat_load_probe import host_headroom_gib, require_lease, source_digest, verify_rank_gpu
from qat_train import BASE, ROOT, init_qat_fsdp2_policy


LENGTHS = {"small": 8}
DEADLINE_SECONDS = 1800
FREE_BEFORE_PHASE_GIB = 7.0
ALLOCATOR_CAP_5090_GIB = 21.0
ALLOCATOR_CAP_4090_GIB = 19.0


def validate_args(args):
    if args.mode != "small":
        raise ValueError("Root diagnostic is limited to the eight-token small mode")
    if args.base.resolve() != BASE.resolve():
        raise ValueError("Only the exact local QAT checkpoint is permitted")
    if args.max_seconds < 1 or args.max_seconds > DEADLINE_SECONDS:
        raise ValueError("max-seconds must be within 1..1800")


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


def inject_explicit_mask(expected_ids, mask, seen):
    """Pass Q0A8R's exact mask through Policy.forward without editing Policy."""
    def hook(_module, args, kwargs):
        from torch import equal
        if (args or set(kwargs) != {"input_ids", "use_cache"} or
                kwargs["use_cache"] is not False or
                not equal(kwargs["input_ids"], expected_ids)):
            raise RuntimeError("Unexpected root-to-text-model call")
        if seen:
            raise RuntimeError("Text model called more than once")
        seen.append(True)
        return args, {**kwargs, "attention_mask": mask}
    return hook


def phase(rank, name):
    import torch
    torch.cuda.synchronize(rank)
    free, total = torch.cuda.mem_get_info(rank)
    row = {"event": "qat_attention_root_phase", "rank": rank, "phase": name,
           "gpu_free_gib": free / 2**30, "gpu_total_gib": total / 2**30,
           "allocated_gib": torch.cuda.memory_allocated(rank) / 2**30,
           "reserved_gib": torch.cuda.memory_reserved(rank) / 2**30,
           "peak_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
           "elapsed_monotonic": time.monotonic()}
    print(json.dumps(row, sort_keys=True), flush=True)
    return row


def check_collective_headroom(rows, *, minimum_gpu_gib, minimum_host_gib):
    if (len(rows) != 6 or any(not isinstance(row, dict) for row in rows) or
            {row.get("rank") for row in rows} != set(range(6))):
        raise RuntimeError("Incomplete six-rank memory gate")
    failures = [row for row in rows if (not math.isfinite(row["gpu_free_gib"]) or
                                      not math.isfinite(row["host_free_gib"]) or
                                      row["gpu_free_gib"] < minimum_gpu_gib or
                                      row["host_free_gib"] < minimum_host_gib)]
    if failures:
        raise RuntimeError("Collective memory gate failed: " + json.dumps(failures, sort_keys=True))


def collective_memory_gate(dist, rank, name, *, minimum_gpu_gib, minimum_host_gib):
    """All ranks decide together at a top-level boundary, before FSDP work."""
    row = phase(rank, name)
    row["host_free_gib"] = host_headroom_gib()
    rows = [None] * 6
    dist.all_gather_object(rows, row)
    check_collective_headroom(rows, minimum_gpu_gib=minimum_gpu_gib,
                              minimum_host_gib=minimum_host_gib)
    return row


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
        collective_memory_gate(dist, rank, "before_allocator_cap",
                               minimum_gpu_gib=18, minimum_host_gib=80)
        def set_allocator_guard():
            _, total = torch.cuda.mem_get_info(rank)
            total_gib = total / 2**30
            if not (23 <= total_gib <= 24 or 31 <= total_gib <= 32):
                raise RuntimeError("Unexpected GPU capacity for guarded probe")
            allocator_cap_gib = (ALLOCATOR_CAP_5090_GIB if total_gib > 28
                                 else ALLOCATOR_CAP_4090_GIB)
            torch.cuda.set_per_process_memory_fraction(allocator_cap_gib / total_gib, rank)
            print(json.dumps({"event": "qat_attention_root_allocator_cap", "rank": rank,
                              "allocator_cap_gib": allocator_cap_gib,
                              "gpu_total_gib": total_gib}), flush=True)
        stage("allocator guard", set_allocator_guard)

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
        phase(rank, "before_load")
        policy, _ = stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))
        collective_memory_gate(dist, rank, "after_load", minimum_gpu_gib=FREE_BEFORE_PHASE_GIB,
                               minimum_host_gib=40)
        contract = mask_contract(policy.config)
        if policy.config.final_logit_softcapping != 30.0:
            raise RuntimeError("Expected softcap 30")
        policy.train()
        gradient_checkpointing = configure_gradient_checkpointing(policy, disabled=True)
        length = LENGTHS[args.mode]
        device = torch.device("cuda", rank)
        ids = torch.arange(length, device=device, dtype=torch.long) % (policy.config.vocab_size - 1) + 1
        ids[0] = policy.config.bos_token_id
        input_mask = torch.ones((1, length), device=device, dtype=torch.long)
        positions = torch.tensor(selected_positions(length), device=device)
        records = {}
        for backend in ("sdpa",):
            check_deadline(started, args.max_seconds)

            def one_pass():
                policy.config._attn_implementation = backend
                if policy.text_model.config is not policy.config:
                    raise RuntimeError("Model and policy attention configs differ")
                for param in policy.parameters():
                    param.grad = None
                seen = []
                handles = []
                text_seen = []
                expected_ids = ids.unsqueeze(0)
                def root_enter(_module, _inputs, _kwargs):
                    phase(rank, "root_forward_hook_enter")
                handles.append(policy.register_forward_pre_hook(root_enter, with_kwargs=True))
                handles.append(policy.text_model.register_forward_pre_hook(
                    inject_explicit_mask(expected_ids, input_mask, text_seen), with_kwargs=True))
                for index, layer in enumerate(policy.text_model.layers):
                    def capture(_module, _inputs, kwargs, *, index=index):
                        kind = policy.config.layer_types[index]
                        check_backend_mask(kwargs.get("attention_mask"), backend, kind, length)
                        seen.append(index)
                        if index in (0, 59):
                            phase(rank, f"attention_layer_{index}_enter")
                    handles.append(layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True))
                torch.cuda.reset_peak_memory_stats(rank)
                collective_memory_gate(dist, rank, "before_root_forward",
                                       minimum_gpu_gib=FREE_BEFORE_PHASE_GIB, minimum_host_gib=40)
                tick = time.monotonic()
                try:
                    with sdpa_kernel(backends=[SDPBackend.MATH]):
                        hidden = policy(expected_ids).squeeze(0)
                        if text_seen != [True] or hidden.shape != (length, policy.config.hidden_size):
                            raise RuntimeError("Root output or injected text-model call differs")
                        if seen != list(range(60)):
                            raise RuntimeError("Incomplete or reordered attention masks")
                        phase(rank, "after_root_forward")
                        if not bool(torch.isfinite(hidden).all().item()):
                            raise RuntimeError("Nonfinite hidden states")
                        torch.cuda.synchronize(rank)
                        forward_seconds = time.monotonic() - tick
                        selected = resum.selected_logprobs(
                            hidden, policy.lm_head, ids, positions, chunk_size=1,
                            softcap=policy.config.final_logit_softcapping)
                        phase(rank, "after_selected_logprobs")
                        if not bool(torch.isfinite(selected).all().item()):
                            raise RuntimeError("Nonfinite selected-token log probability")
                        loss = -selected.float().mean()
                    collective_memory_gate(dist, rank, "before_backward",
                                           minimum_gpu_gib=2.0, minimum_host_gib=40)
                    with sdpa_kernel(backends=[SDPBackend.MATH]):
                        loss.backward()
                    phase(rank, "after_backward")
                    collective_memory_gate(dist, rank, "after_backward_gate",
                                           minimum_gpu_gib=2.0, minimum_host_gib=40)
                    torch.cuda.synchronize(rank)
                    backward_seconds = time.monotonic() - tick - forward_seconds
                    audit = gradient_audit(policy)
                    values = hidden.index_select(0, positions - 1).detach().float().cpu()
                    free, _ = torch.cuda.mem_get_info(rank)
                    return {"backend": backend, "forward_seconds": forward_seconds,
                            "backward_seconds": backward_seconds, "loss": loss.detach().float().item(),
                            "gradient_audit": audit,
                            "selected_hidden": values.tolist(),
                            "selected_logprobs": selected.detach().float().cpu().tolist(),
                            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(rank) / 2**30,
                            "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
                            "gpu_free_after_gib": free / 2**30,
                            "host_available_after_gib": host_headroom_gib()}
                finally:
                    for handle in handles:
                        handle.remove()

            records[backend] = stage(backend + " forward/backward", one_pass)
            print(json.dumps({"event": "qat_attention_root_pass", "rank": rank,
                              "mode": args.mode, "gradient_checkpointing": gradient_checkpointing,
                              **records[backend]}, sort_keys=True), flush=True)
            check_deadline(started, args.max_seconds)
        return {"event": "qat_attention_root_probe", "status": "pass", "rank": rank,
                "mode": args.mode, "sequence_tokens": length, "attention_mask_contract": contract,
                "gradient_checkpointing": gradient_checkpointing,
                "source": before, "passes": records, "flex_deferred": True,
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
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), sort_keys=True), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "qat_attention_root_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "mode": args.mode,
                          "gradient_checkpointing": False,
                          "error": str(exc), "traceback": traceback.format_exc(limit=8)}), flush=True)
        raise


if __name__ == "__main__":
    main()
