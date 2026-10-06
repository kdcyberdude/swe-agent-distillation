"""No-update 1025-token checkpointed backward, linked to CKPT1 forward receipts."""

import argparse
from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback

import qat_attention_1025_probe as base
from qat_attention_1025_stack_probe import install_operation_trace
from qat_attention_1025_trace_probe import install_layer_trace


LAB = Path(__file__).resolve().parents[1]
MODEL = LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct"
OUTPUT = LAB / "experiments/Q0A1025CKPTBACK0"
FORWARD = LAB / "experiments/Q0A1025CKPT1"
MODEL_SHA256 = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
FORWARD_MANIFEST_SHA256 = "6db3a6839fa89535fd05dae57d3df56fde3e18cb2fec114ea4d8bf923bff61a7"
CAP_GIB = {"5090": 21.0, "4090": 19.0}
FORWARD_SHA256 = (
    "1f13402f6bb74c263cc9116f992ccebfc492a46324a246394a79ec8d6cae0abb",
    "fc2c84d1d2112ade2d62c47abbbb74d845d675a203f215899ebb854a3f3c4464",
    "5d80e9009731cf364502d1e0f5d538e0ef3396b749faefffef5a4d436b5b9b57",
    "a8a05d4283679849a5de849c358579c487d1f720065dbed39d5608965c097dea",
    "6026eb52a3b4aeb439d6477c4fab2a7d96aae506bc302d0003f7a76044a8ee92",
    "d39c773d22ac0149ec07cd1c81a0953bf4b7eb22d6c87c5cdc5e34bad078de64",
)
UUIDS = (
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445",
    "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
)
_SECRET = re.compile(r"(?i)\b(password|secret|token|api[_-]?key)\b\s*[:=]\s*[^\s,;]+")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_args(args):
    if (args.base.resolve() != MODEL.resolve() or args.output_dir.resolve() != OUTPUT.resolve()
            or args.forward_receipt.resolve() != FORWARD.resolve()
            or args.phase != "backward" or args.max_seconds != 900):
        raise ValueError("Only the exact CKPTBACK0 backward contract is permitted")
    if base.CAP_GIB != CAP_GIB:
        raise RuntimeError("Original 21/19 GiB allocator caps changed")


def validate_forward(rank, current_source):
    """Prospective measured-risk gate replacing the old peak+4 GiB heuristic.

    This validates the exact successful CKPT1 receipt; runtime physical free and
    cap checks are added by measured_risk_gate() and the inherited phase gates.
    """
    if not 0 <= rank < 6 or sha256(FORWARD / "manifest.json") != FORWARD_MANIFEST_SHA256:
        raise ValueError("CKPT1 manifest or rank changed")
    for other_rank, digest in enumerate(FORWARD_SHA256):
        if sha256(FORWARD / f"rank_{other_rank}.json") != digest:
            raise ValueError(f"CKPT1 rank {other_rank} receipt bytes changed")
    path = FORWARD / f"rank_{rank}.json"
    row = json.loads(path.read_text())
    expected_cap = CAP_GIB["5090" if rank in (0, 1, 5) else "4090"]
    peak = row.get("peak_cuda_reserved_gib")
    if (row.get("rank") != rank or row.get("status") != "pass"
            or row.get("phase") != "forward" or row.get("sequence_tokens") != 1025
            or row.get("selected_positions") != [1023, 1024]
            or row.get("source_sha256_from_manifest_unverified") != MODEL_SHA256
            or current_source != MODEL_SHA256
            or row.get("gpu_identity", {}).get("uuid") != UUIDS[rank]
            or row.get("allocator_guard", {}).get("allocator_cap_gib") != expected_cap
            or row.get("gradient_checkpointing") is not True
            or row.get("observed_is_gradient_checkpointing") is not True
            or row.get("all_mask_layers_checked") != 60
            or row.get("optimizer_step") is not False
            or type(peak) not in (float, int) or not math.isfinite(peak)
            or not 0 < peak < expected_cap
            or type(row.get("max_abs_logprob_reference_delta")) not in (float, int)
            or not math.isfinite(row["max_abs_logprob_reference_delta"])
            or row["max_abs_logprob_reference_delta"] > 0.02):
        raise ValueError(f"CKPT1 rank {rank} forward receipt differs from frozen contract")
    return row


def measured_risk_gate(receipt, current_source, rank):
    """No +4 GiB forward-peak allowance; require actual cap and physical reserve."""
    import torch
    validate_forward(rank, current_source)
    if receipt != json.loads((FORWARD / f"rank_{rank}.json").read_text()):
        raise ValueError("Inherited forward receipt differs from hash-pinned CKPT1 receipt")
    free, total = torch.cuda.mem_get_info(rank)
    free_gib = free / 2**30
    expected_cap = CAP_GIB["5090" if rank in (0, 1, 5) else "4090"]
    if free_gib < 2.0 or torch.cuda.memory_reserved(rank) / 2**30 >= expected_cap:
        raise RuntimeError("Measured-risk physical reserve or allocator cap gate failed")
    return {"gate": "ckpt1_receipt_and_live_memory_v1", "physical_free_gib": free_gib,
            "device_total_gib": total / 2**30, "allocator_cap_gib": expected_cap,
            "historical_peak_plus_4gib_gate": "explicitly_replaced_for_diagnostic_only"}


def local_gradient_audit(policy, original):
    """Check each local shard, then retain the distributed nonzero q/v audit."""
    import torch
    import torch.distributed as dist
    squares = {"q_proj": 0.0, "v_proj": 0.0}
    error = None
    for name, param in policy.named_parameters():
        grad = param.grad
        if not param.requires_grad:
            if grad is not None:
                error = error or f"Frozen base gradient on this rank: {name}"
            continue
        if grad is None:
            error = error or f"Missing adapter gradient on this rank: {name}"
            continue
        value = grad.to_local() if hasattr(grad, "to_local") else grad
        if not bool(torch.isfinite(value).all().item()):
            error = error or f"Nonfinite adapter gradient on this rank: {name}"
            continue
        if name.endswith("lora_B.weight"):
            target = "q_proj" if ".q_proj." in name else "v_proj" if ".v_proj." in name else None
            if target is None:
                error = error or f"Unexpected adapter target: {name}"
            else:
                squares[target] += value.float().square().sum().item()
    if any(not math.isfinite(value) or value < 0 for value in squares.values()):
        error = error or "This rank has a nonfinite q/v LoRA B gradient"
    # Bring every rank to the same decision before the inherited audit's all-reduce.
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError(f"Local gradient audit failed by rank: {errors}")
    elif error:
        raise RuntimeError(error)
    return {**original(policy), "local_q_lora_B_grad_norm": math.sqrt(squares["q_proj"]),
            "local_v_lora_B_grad_norm": math.sqrt(squares["v_proj"])}


def run(args):
    validate_args(args)
    rank = int(os.environ["LOCAL_RANK"])
    validate_forward(rank, MODEL_SHA256)  # CPU fail-closed before any CUDA load.
    import torch.distributed as dist

    original_gate = base.forward_receipt_gate
    original_init = base.init_qat_fsdp2_policy
    original_checkpointing = base.configure_gradient_checkpointing
    original_gradient_audit = base.gradient_audit
    original_phase = base.phase
    original_destroy = dist.destroy_process_group
    closures = []
    saved = False
    checkpoint_observed = []
    latest_phase = ["preload"]
    backward_started = [False]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def save_exception(exc, origin):
        nonlocal saved
        if saved:
            return
        path = OUTPUT / f"{origin}_exception_rank_{rank}.json"
        frames = traceback.extract_tb(exc.__traceback__)[-12:]
        memory = {}
        try:
            import torch
            free, total = torch.cuda.mem_get_info(rank)
            memory = {"physical_free_gib": free / 2**30, "device_total_gib": total / 2**30,
                      "allocated_gib": torch.cuda.memory_allocated(rank) / 2**30,
                      "reserved_gib": torch.cuda.memory_reserved(rank) / 2**30,
                      "peak_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30}
        except Exception as memory_exc:
            memory = {"error": type(memory_exc).__name__}
        with path.open("x") as stream:
            json.dump({"rank": rank, "phase": origin, "status": "failed",
                       "exception_type": type(exc).__module__ + "." + type(exc).__qualname__,
                       "reason": _SECRET.sub(r"\1=[REDACTED]", str(exc))[:2048],
                       "reason_truncated": len(str(exc)) > 2048,
                       "monotonic_ns": time.monotonic_ns(),
                       "utc_time": datetime.now(timezone.utc).isoformat(),
                       "latest_phase": latest_phase[0], "memory": memory,
                       "frames": [{"file": Path(frame.filename).name, "line": frame.lineno,
                                   "function": frame.name} for frame in frames],
                       "forward_receipt_sha256": FORWARD_SHA256[rank]}, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        saved = True

    def destroy_after_receipt(*a, **kw):
        exc = sys.exc_info()[1]
        if exc is not None:
            save_exception(exc, "backward" if backward_started[0] else "forward")
        try:
            return original_destroy(*a, **kw)
        except Exception as teardown_exc:
            if exc is None:
                save_exception(teardown_exc, "teardown")
            raise

    def checked_checkpointing(policy, *, disabled):
        if disabled is not False:
            raise RuntimeError("Inherited backward checkpointing call changed")
        enabled = original_checkpointing(policy, disabled=False)
        state = getattr(policy.text_model, "is_gradient_checkpointing", None)
        if enabled is not True or state is not True or checkpoint_observed:
            raise RuntimeError("Checkpointing not observed before backward forward pass")
        checkpoint_observed.append(True)
        with (OUTPUT / f"checkpoint_state_rank_{rank}.json").open("x") as stream:
            json.dump({"rank": rank, "is_gradient_checkpointing": state,
                       "use_reentrant": False, "forward_receipt_sha256": FORWARD_SHA256[rank],
                       "allocator_cap_gib": CAP_GIB["5090" if rank in (0, 1, 5) else "4090"]},
                      stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return enabled

    def recorded_phase(phase_rank, name):
        row = original_phase(phase_rank, name)
        latest_phase[0] = name
        if name == "before_backward":
            backward_started[0] = True
        if name in ("before_backward", "after_backward"):
            emit({"boundary": "backward_progress", "event": name,
                  "monotonic_ns": time.monotonic_ns()})
        with (OUTPUT / f"memory_rank_{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if row["gpu_free_gib"] < 2.0:
            raise RuntimeError("Physical GPU free memory below 2 GiB at phase boundary")
        return row

    with (OUTPUT / f"trace_rank_{rank}.jsonl").open("x") as trace, \
            (OUTPUT / f"stack_rank_{rank}.txt").open("x") as stack:
        def emit(row):
            trace.write(json.dumps({"rank": rank, **row}, sort_keys=True) + "\n")
            trace.flush()

        def traced_init(policy, model_path):
            loaded = original_init(policy, model_path)
            handles = install_layer_trace(loaded[0], emit)
            closures.append(lambda: [handle.remove() for handle in handles])
            closures.append(install_operation_trace(loaded[0], emit))
            gradient_handles = []
            for name, param in loaded[0].named_parameters():
                if param.requires_grad and name.endswith("lora_B.weight") and (
                        ".q_proj." in name or ".v_proj." in name):
                    def mark_gradient(gradient, *, name=name):
                        emit({"boundary": "backward_progress", "event": "lora_B_gradient",
                              "parameter": name, "monotonic_ns": time.monotonic_ns()})
                        return gradient
                    gradient_handles.append(param.register_hook(mark_gradient))
            if not gradient_handles:
                raise RuntimeError("No q/v LoRA B parameter hooks installed")
            closures.append(lambda: [handle.remove() for handle in gradient_handles])
            emit({"event": "trace_installed", "layer_count": 60,
                  "backward_gradient_hooks": len(gradient_handles),
                  "monotonic_ns": time.monotonic_ns()})
            return loaded

        faulthandler.register(signal.SIGUSR1, file=stack, all_threads=True, chain=False)
        emit({"event": "stack_signal_ready", "signal": "SIGUSR1", "pid": os.getpid(),
              "monotonic_ns": time.monotonic_ns()})
        base.forward_receipt_gate = measured_risk_gate
        base.init_qat_fsdp2_policy = traced_init
        base.configure_gradient_checkpointing = checked_checkpointing
        base.gradient_audit = lambda policy: local_gradient_audit(policy, original_gradient_audit)
        base.phase = recorded_phase
        dist.destroy_process_group = destroy_after_receipt
        try:
            result = base.run(args)
            emit({"event": "trace_complete", "monotonic_ns": time.monotonic_ns()})
        except Exception as exc:
            if not saved:
                save_exception(exc, "post_teardown")
            raise
        finally:
            dist.destroy_process_group = original_destroy
            base.init_qat_fsdp2_policy = original_init
            base.forward_receipt_gate = original_gate
            base.configure_gradient_checkpointing = original_checkpointing
            base.gradient_audit = original_gradient_audit
            base.phase = original_phase
            faulthandler.unregister(signal.SIGUSR1)
            for close in reversed(closures):
                close()
    gradients = result.get("gradients") or {}
    if (result.get("phase") != "backward" or result.get("optimizer_step") is not False
            or result.get("gradient_checkpointing") is not True
            or checkpoint_observed != [True]
            or type(result.get("loss")) not in (int, float)
            or not math.isfinite(result["loss"])
            or result.get("allocator_guard", {}).get("allocator_cap_gib")
            != CAP_GIB["5090" if rank in (0, 1, 5) else "4090"]
            or any(type(gradients.get(key)) not in (int, float) or
                   not math.isfinite(gradients[key]) or gradients[key] <= 0
                   for key in ("q_lora_B_grad_norm", "v_lora_B_grad_norm"))
            or any(type(gradients.get(key)) not in (int, float) or
                   not math.isfinite(gradients[key]) or gradients[key] < 0
                   for key in ("local_q_lora_B_grad_norm", "local_v_lora_B_grad_norm"))
            or gradients.get("frozen_base_parameters_with_grad") != 0
            or gradients.get("nonfinite_adapter_gradients") != 0):
        raise RuntimeError("Incomplete or invalid checkpointed backward result")
    return {**result, "forward_receipt_sha256": FORWARD_SHA256[rank],
            "observed_is_gradient_checkpointing": checkpoint_observed[0],
            "backward_admission_gate": "ckpt1_receipt_and_live_memory_v1"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--phase", choices=("backward",), required=True)
    parser.add_argument("--forward-receipt", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    with (OUTPUT / f"rank_{result['rank']}.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
