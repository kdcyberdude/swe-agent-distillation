"""One-shot, lease-bound primitive test; no model weights or optimizer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from types import SimpleNamespace
import uuid


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
RUN_ID = "GEMMAEFFICIENTKERNEL1"
OUT = LAB / "experiments" / RUN_ID
MANIFEST = OUT / "manifest.json"
UNIT = "grpo-lab-gemmaefficientkernel1.service"
TORCH_GIT = "cf30153c4c131c8164ee7798e5022d810682e2cb"
GPU_UUIDS = ["GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4", "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445"]
CASES = [["full_short", 16, 512, 4, None], ["full_stride", 65, 512, 4, None],
         ["sliding_boundary", 1025, 256, 16, 1024]]
GATE = {"output_mean_abs_max": 0.01, "output_max_abs_max": 0.05,
        "gradient_mean_abs_max": 0.05, "gradient_max_abs_max": 0.5}
SEED = 2026093014
SOURCE_FILES = {"grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py",
                "grpo_workstation_lab/adapters/gemma_efficient_attention_v1.py",
                "grpo_workstation_lab/tests/test_gemma_efficient_kernel_probe_v1.py",
                "grpo_workstation_lab/experiments/CONTEXTBACKENDCPU1.json",
                "models/gemma-4-31b-it-qat-w4a16-ct/config.json",
                "benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py"}
COMMAND = ["/usr/bin/env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=0,2",
           "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "PYTHONDONTWRITEBYTECODE=1",
           str(ROOT / "benchmarks/.venv/bin/python"), str(Path(__file__)), "--execute"]
REQUEST = {"artifact_root": str(OUT), "physical_gpu_indices": [0, 2], "gpu_uuids": GPU_UUIDS,
           "ports": [], "cpu_threads": 2, "host_ram_peak_gib_estimate": 2,
           "host_ram_reserve_gib": 32, "docker_slots": 0, "disk_free_min_gib": 100,
           "disk_output_quota_gib": 1, "per_gpu_peak_vram_gib_estimate": 3,
           "per_gpu_reserve_gib": 2, "timeout_seconds": 300, "timeout_stop_seconds": 90}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def validate(manifest, execute=False):
    if (manifest["id"] != RUN_ID or manifest["cases"] != CASES or
            manifest["numerical_gate"] != GATE or manifest["seed"] != SEED or
            manifest["resource_request"] != REQUEST or manifest["optimizer_step"] is not False or
            manifest["model_loaded"] is not False or manifest["torch_git"] != TORCH_GIT or
            manifest["command"] != COMMAND or set(manifest["code_sha256"]) != SOURCE_FILES):
        raise ValueError("Frozen primitive contract changed")
    for relative, expected in manifest["code_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Pinned source changed: {relative}")
    if execute:
        review = manifest.get("independent_review") or {}
        report = Path(review.get("artifact_path", ""))
        if (manifest["admission"] != "approved_after_independent_review" or
                review.get("decision") != "approved" or not report.is_file() or
                not report.resolve().is_relative_to(LAB / "reports") or
                sha(report) != review.get("artifact_sha256") or
                "APPROVED_GEMMAEFFICIENTKERNEL1" not in report.read_text()):
            raise ValueError("Independent exact-byte review absent or changed")


def owned_lease(manifest_sha):
    if (os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or
            os.environ.get("CUDA_VISIBLE_DEVICES") != "0,2"):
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
    if (len(leases) != 1 or leases[0]["unit"] != UNIT or
            leases[0]["gpu_uuids"] != GPU_UUIDS or leases[0]["ports"] or
            leases[0]["docker_slots"] != 0):
        raise ValueError("Exact own lease differs")
    show = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "MainPID",
                           "-p", "InvocationID", "-p", "ActiveState"],
                          text=True, capture_output=True, check=True).stdout
    fields = dict(line.split("=", 1) for line in show.splitlines())
    if fields["MainPID"] != str(os.getpid()) or fields["ActiveState"] != "active" or not fields["InvocationID"]:
        raise ValueError("Execution is not the original active unit main process")
    launch = json.loads((OUT / "launch.json").read_text())
    invocation = re.search(r"invocation ID: ([0-9a-f]{32})", launch["stderr"])
    if (leases[0]["main_pid_at_launch"] != str(os.getpid()) or invocation is None or
            fields["InvocationID"] != invocation.group(1) or
            launch["source_sha256"].get(str(MANIFEST.relative_to(ROOT))) != manifest_sha):
        raise ValueError("Launcher manifest snapshot differs")
    return {"main_pid": os.getpid(), "invocation_id": fields["InvocationID"],
            "manifest_sha256": manifest_sha}


def metrics(actual, reference):
    import torch
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError("Nonfinite output or gradient")
    delta = (actual.float() - reference.float()).abs()
    return {"mean_abs": delta.mean().item(), "max_abs": delta.max().item()}


def require_backend(names):
    if ("aten::_scaled_dot_product_efficient_attention" not in names or
            "aten::_scaled_dot_product_efficient_attention_backward" not in names or
            "aten::_scaled_dot_product_attention_math" in names or
            "aten::_scaled_dot_product_flash_attention" in names):
        raise ValueError("Efficient forward/backward operator trace missing or fallback observed")


def passes_gate(diffs):
    return (diffs["output"]["mean_abs"] <= GATE["output_mean_abs_max"] and
            diffs["output"]["max_abs"] <= GATE["output_max_abs_max"] and
            all(diffs[name]["mean_abs"] <= GATE["gradient_mean_abs_max"] and
                diffs[name]["max_abs"] <= GATE["gradient_max_abs_max"] for name in ("q", "k", "v")))


def run(manifest):
    validate(manifest, execute=True)
    identity = owned_lease(sha(MANIFEST))
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from gemma_efficient_attention_v1 import efficient_attention_forward
    if torch.version.git_version != TORCH_GIT or torch.cuda.device_count() != 2:
        raise ValueError("Torch revision or visible device count changed")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    save("start.json", {**identity, "status": "primitive_started", "model_loaded": False,
                        "torch_version": torch.__version__, "torch_git": torch.version.git_version})
    finished = []
    for device_index, expected_uuid in enumerate(GPU_UUIDS):
        torch.cuda.set_device(device_index)
        prop = torch.cuda.get_device_properties(device_index)
        actual_uuid = "GPU-" + str(uuid.UUID(bytes=bytes(prop.uuid.bytes)))
        if actual_uuid != expected_uuid:
            raise ValueError("Actual CUDA device UUID differs from own lease")
        torch.cuda.set_per_process_memory_fraction(2 * 2**30 / prop.total_memory, device_index)
        for case_index, (name, length, dimension, kv_heads, window) in enumerate(CASES):
            if torch.cuda.mem_get_info(device_index)[0] < 5 * 2**30:
                raise ValueError("Five-GiB pre-case GPU headroom required")
            tag = f"gpu_{device_index}_{name}"
            generator = torch.Generator(device="cpu").manual_seed(SEED + case_index)
            def tensor(heads):
                x = torch.randn((1, heads, length, dimension), generator=generator)
                x = x / x.square().mean(-1, keepdim=True).sqrt()
                return x.to(device_index, dtype=torch.bfloat16).requires_grad_(True)
            q, k, v = tensor(32), tensor(kv_heads), tensor(kv_heads)
            upstream = torch.randn((1, length, 32, dimension), generator=generator).to(device_index)
            mask = None
            if window is not None:
                positions = torch.arange(length, device=device_index)
                mask = ((positions[:, None] >= positions[None, :]) &
                        (positions[:, None] - positions[None, :] < window))[None, None]
            module = SimpleNamespace(num_key_value_groups=32 // kv_heads,
                                     is_causal=True, sliding_window=window)
            save(tag + "_started.json", {**identity, "gpu_uuid": actual_uuid,
                 "name": prop.name, "compute_capability": [prop.major, prop.minor],
                 "case": CASES[case_index], "seed": SEED + case_index})
            torch.cuda.reset_peak_memory_stats(device_index)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                reference = torch.nn.functional.scaled_dot_product_attention(
                    q, k.repeat_interleave(32 // kv_heads, 1), v.repeat_interleave(32 // kv_heads, 1),
                    attn_mask=mask, is_causal=mask is None, scale=1.0).transpose(1, 2)
                reference_grads = torch.autograd.grad((reference.float() * upstream).sum(), (q, k, v))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
                output, _ = efficient_attention_forward(module, q, k, v, mask, scaling=1.0)
                grads = torch.autograd.grad((output.float() * upstream).sum(), (q, k, v))
            torch.cuda.synchronize(device_index)
            names = [event.key for event in trace.key_averages()]
            require_backend(names)
            diffs = {"output": metrics(output, reference),
                     **{name: metrics(got, ref) for name, got, ref in zip(("q", "k", "v"), grads, reference_grads)}}
            passed = passes_gate(diffs)
            values = {"q": q, "k": k, "v": v, "upstream": upstream, "mask": mask,
                      "output": output, "reference": reference,
                      **{f"{kind}_{name}": value for kind, rows in (("gradient", grads), ("reference_gradient", reference_grads))
                         for name, value in zip(("q", "k", "v"), rows)}}
            path = OUT / (tag + ".pt")
            free_bytes, _ = torch.cuda.mem_get_info(device_index)
            if free_bytes < 2 * 2**30 or shutil.disk_usage(OUT).free < 100 * 2**30:
                raise ValueError("GPU or disk reserve breached")
            with path.open("xb") as stream:
                torch.save({key: None if value is None else value.detach().cpu() for key, value in values.items()}, stream)
            row = {**identity, "gpu_uuid": actual_uuid, "case": CASES[case_index],
                   "seed": SEED + case_index, "differences": diffs, "passed_primitive_screen": passed,
                   "operator_names": names, "tensor_artifact_sha256": sha(path),
                   "free_gpu_bytes_before_cpu_export": free_bytes,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(device_index)}
            save(tag + ".json", row)
            finished.append(row)
            del q, k, v, upstream, mask, output, reference, grads, reference_grads, values
            torch.cuda.empty_cache()
            if not passed:
                raise ValueError("Frozen primitive numerical screen failed; preserve completed tensors")
    save("result.json", {**identity, "status": "passed_primitive_screen", "cases": finished,
                         "optimizer_step": False, "model_loaded": False,
                         "qualified_for_policy_parity": False, "qualified_for_target_length": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if args.dry_run:
        validate(manifest)
        print(json.dumps({"dry_run": True, "manifest_sha256": sha(MANIFEST), "cases": CASES,
                          "gpu_load": False, "model_loaded": False, "optimizer_step": False}))
    else:
        try:
            run(manifest)
        except Exception as error:
            save("failure.json", {"status": "failed_primitive", "error": repr(error),
                                   "manifest_sha256": sha(MANIFEST), "optimizer_step": False})
            raise


if __name__ == "__main__":
    main()
