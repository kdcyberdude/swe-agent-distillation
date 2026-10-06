"""Bounded tiled-attention CUDA candidate; no checkpoint weights or optimizer."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from types import SimpleNamespace
import uuid

from gemma_efficient_kernel_probe_v1 import (GATE, GPU_UUIDS, TORCH_GIT, metrics,
                                          passes_gate, require_backend, sha)

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
RUN_ID = "GEMMATILEDKERNEL1"
OUT = LAB / "experiments" / RUN_ID
MANIFEST = OUT / "manifest.json"
UNIT = "grpo-lab-gemmatiledkernel1.service"
CASES = [["full_offset_tail", 1025, 512, 4, None],
         ["sliding_offset_unaligned", 1027, 256, 16, 1024]]
SEED = 2026093030
REQUEST = {"artifact_root": str(OUT), "physical_gpu_indices": [0, 2], "gpu_uuids": GPU_UUIDS,
           "ports": [], "cpu_threads": 2, "host_ram_peak_gib_estimate": 2,
           "host_ram_reserve_gib": 32, "docker_slots": 0, "disk_free_min_gib": 100,
           "disk_output_quota_gib": 1, "per_gpu_peak_vram_gib_estimate": 3,
           "per_gpu_reserve_gib": 2, "timeout_seconds": 300, "timeout_stop_seconds": 90}
COMMAND = ["/usr/bin/env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=0,2",
           "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "PYTHONDONTWRITEBYTECODE=1",
           str(ROOT / "benchmarks/.venv/bin/python"), str(Path(__file__)), "--execute"]
SOURCE_FILES = {"grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py",
                "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py",
                "grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py",
                "grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v1.py",
                "grpo_workstation_lab/reports/gemma_tiled_efficient_training_v1_cpu_candidate.json",
                "models/gemma-4-31b-it-qat-w4a16-ct/config.json",
                "benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py",
                "benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py"}


def validate(manifest, execute=False):
    if (manifest["id"] != RUN_ID or manifest["cases"] != CASES or manifest["seed"] != SEED
            or manifest["numerical_gate"] != GATE or manifest["resource_request"] != REQUEST
            or manifest["command"] != COMMAND or manifest["query_chunk_tokens"] != 1024
            or manifest["torch_git"] != TORCH_GIT or manifest["model_loaded"] is not False
            or manifest["optimizer_step"] is not False or set(manifest["code_sha256"]) != SOURCE_FILES):
        raise ValueError("Frozen tiled primitive contract changed")
    for relative, expected in manifest["code_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Pinned source changed: {relative}")
    if execute:
        review = manifest.get("independent_review") or {}
        report = Path(review.get("artifact_path", ""))
        if (manifest["admission"] != "approved_after_independent_review"
                or review.get("decision") != "approved" or not report.is_file()
                or not report.resolve().is_relative_to(LAB / "reports")
                or sha(report) != review.get("artifact_sha256")
                or "APPROVED_GEMMATILEDKERNEL1" not in report.read_text()):
            raise ValueError("Independent exact-byte review absent or changed")


def owned_lease(manifest_sha):
    if (os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,2"):
        raise ValueError("Exact visible GPU mapping required")
    deadline = time.monotonic() + 10
    while True:
        state = json.loads((LAB / "orchestration/state.json").read_text())
        leases = [row for row in state["active_lab_jobs"] if row["id"] == RUN_ID]
        if leases:
            break
        if time.monotonic() >= deadline:
            raise ValueError("Own lease did not arrive within ten seconds")
        time.sleep(0.1)
    if (len(leases) != 1 or leases[0]["unit"] != UNIT or leases[0]["gpu_uuids"] != GPU_UUIDS
            or leases[0]["ports"] or leases[0]["docker_slots"] != 0):
        raise ValueError("Exact own lease differs")
    show = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "MainPID",
                           "-p", "InvocationID", "-p", "ActiveState"],
                          capture_output=True, text=True, check=True).stdout
    fields = dict(line.split("=", 1) for line in show.splitlines())
    launch = json.loads((OUT / "launch.json").read_text())
    invocation = re.search(r"invocation ID: ([0-9a-f]{32})", launch["stderr"])
    if (fields["ActiveState"] != "active" or fields["MainPID"] != str(os.getpid())
            or leases[0]["main_pid_at_launch"] != str(os.getpid()) or invocation is None
            or fields["InvocationID"] != invocation.group(1)
            or launch["source_sha256"].get(str(MANIFEST.relative_to(ROOT))) != manifest_sha):
        raise ValueError("Original unit or launcher snapshot differs")
    return {"main_pid": os.getpid(), "invocation_id": fields["InvocationID"],
            "manifest_sha256": manifest_sha}


def save(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def require_tiled_trace(counts, tiles):
    require_backend(list(counts))
    if (counts["aten::_scaled_dot_product_efficient_attention"] < 2 * tiles
            or counts["aten::_scaled_dot_product_efficient_attention_backward"] < tiles):
        raise ValueError("Efficient checkpoint recomputation or tile backward missing")


def run(manifest):
    validate(manifest, execute=True)
    identity = owned_lease(sha(MANIFEST))
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from gemma_tiled_efficient_training_v1 import QUERY_CHUNK, TrainingMask, tiled_attention_forward

    if torch.version.git_version != TORCH_GIT or torch.cuda.device_count() != 2 or QUERY_CHUNK != 1024:
        raise ValueError("Torch revision, devices or query chunk changed")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    save("start.json", {**identity, "torch_git": torch.version.git_version,
                         "torch_version": torch.__version__, "model_loaded": False})
    completed = []
    for device, expected_uuid in enumerate(GPU_UUIDS):
        torch.cuda.set_device(device)
        properties = torch.cuda.get_device_properties(device)
        actual_uuid = "GPU-" + str(uuid.UUID(bytes=bytes(properties.uuid.bytes)))
        if actual_uuid != expected_uuid:
            raise ValueError("Actual device UUID differs from lease")
        torch.cuda.set_per_process_memory_fraction(2 * 2**30 / properties.total_memory, device)
        for index, (name, length, dimension, kv_heads, window) in enumerate(CASES):
            if torch.cuda.mem_get_info(device)[0] < 5 * 2**30:
                raise ValueError("Five-GiB pre-case GPU headroom required")
            tag = f"gpu_{device}_{name}"
            save(tag + "_started.json", {**identity, "gpu_uuid": actual_uuid, "case": CASES[index],
                "device_name": properties.name, "compute_capability": [properties.major, properties.minor]})
            generator = torch.Generator(device="cpu").manual_seed(SEED + index)
            def tensor(heads):
                value = torch.randn(1, heads, length, dimension, generator=generator)
                value = value / value.square().mean(-1, keepdim=True).sqrt()
                return value.to(device, dtype=torch.bfloat16).requires_grad_(True)
            q, k, v = tensor(32), tensor(kv_heads), tensor(kv_heads)
            upstream = torch.randn(1, length, 32, dimension, generator=generator).to(device)
            positions = torch.arange(length, device=device)
            dense = positions[:, None] >= positions[None, :]
            if window is not None:
                dense &= positions[None, :] > positions[:, None] - window
            torch.cuda.reset_peak_memory_stats(device)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                reference = torch.nn.functional.scaled_dot_product_attention(
                    q, k.repeat_interleave(32 // kv_heads, 1), v.repeat_interleave(32 // kv_heads, 1),
                    attn_mask=dense[None, None], scale=1.0).transpose(1, 2)
                reference_gradients = torch.autograd.grad((reference.float() * upstream).sum(), (q, k, v))
            module = SimpleNamespace(num_key_value_groups=32 // kv_heads, is_causal=True, sliding_window=window)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
                output, _ = tiled_attention_forward(module, q, k, v, TrainingMask(length, window), scaling=1.0)
                gradients = torch.autograd.grad((output.float() * upstream).sum(), (q, k, v))
            torch.cuda.synchronize(device)
            counts = {event.key: event.count for event in trace.key_averages()}
            differences = {"output": metrics(output, reference),
                **{key: metrics(actual, expected) for key, actual, expected in
                   zip(("q", "k", "v"), gradients, reference_gradients)}}
            values = {"q": q, "k": k, "v": v, "upstream": upstream, "dense_reference_mask": dense,
                      "output": output, "reference": reference,
                      **{f"{kind}_{key}": value for kind, rows in
                         (("gradient", gradients), ("reference_gradient", reference_gradients))
                         for key, value in zip(("q", "k", "v"), rows)}}
            free, _ = torch.cuda.mem_get_info(device)
            if free < 2 * 2**30 or shutil.disk_usage(OUT).free < 100 * 2**30:
                raise ValueError("GPU or disk reserve breached")
            tensor_path = OUT / (tag + ".pt")
            with tensor_path.open("xb") as stream:
                torch.save({key: value.detach().cpu() for key, value in values.items()}, stream)
            row = {**identity, "gpu_uuid": actual_uuid, "case": CASES[index], "seed": SEED + index,
                   "differences": differences, "operator_counts": counts, "tensor_sha256": sha(tensor_path),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                   "gpu_free_bytes_before_export": free, "numerical_pass": passes_gate(differences)}
            save(tag + ".json", row)
            require_tiled_trace(counts, (length + QUERY_CHUNK - 1) // QUERY_CHUNK)
            if not row["numerical_pass"]:
                raise ValueError("Tiled numerical screen failed; retain completed tensors")
            completed.append(row)
            del q, k, v, upstream, dense, output, reference, gradients, reference_gradients, values
            torch.cuda.empty_cache()
    save("result.json", {**identity, "status": "passed_tiled_primitive_screen", "cases": completed,
                         "model_loaded": False, "optimizer_step": False,
                         "policy_parity_qualified": False, "target_context_qualified": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--execute", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if args.dry_run:
        validate(manifest)
        print(json.dumps({"dry_run": True, "cases": CASES, "gpu_load": False}))
    else:
        try:
            run(manifest)
        except Exception as error:
            save("failure.json", {"status": "failed_tiled_primitive", "error": repr(error),
                                   "manifest_sha256": sha(MANIFEST), "optimizer_step": False})
            raise
