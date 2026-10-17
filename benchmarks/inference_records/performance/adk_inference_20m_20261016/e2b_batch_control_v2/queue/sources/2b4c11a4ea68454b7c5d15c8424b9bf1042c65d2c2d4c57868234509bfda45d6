"""Bounded operation qualification after a successful six-GPU model baseline."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

def baseline_ready(directory, audit_path=None):
    receipt = json.loads((directory / "receipt.json").read_text())
    if audit_path is not None:
        # Timings precede profiling. A failed profiler must remain a failed job,
        # but need not invalidate complete, separately audited measurements.
        audit = json.loads(audit_path.read_text())
        if not (audit["timing_complete"] and audit["timing_samples"] == 63
                and audit["quality_cohorts"] == 7):
            raise ValueError("Incomplete baseline measurement audit")
        for name, expected in audit["files"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Baseline evidence changed: {name}")
        for case in [f"small-gpu{i}" for i in range(6)] + ["large-pp6"]:
            required = [f"worker/{case}/{s}.{i}.json"
                        for s in ("short", "batch", "long") for i in range(3)]
            required += [f"worker/{case}/quality.json", f"worker/{case}/provenance.json"]
            if not all(name in audit["files"] for name in required):
                raise ValueError("Missing baseline evidence in audit")
        return
    if receipt["exit_code"] != 0 or receipt["reason"] != "completed":
        raise ValueError("Measure a successful stock baseline before candidate GPU work")
    worker = directory / "worker"
    if json.loads((worker / "completion.json").read_text())["failed"]:
        raise ValueError("Baseline contains failed model cases")
    for name in [f"small-gpu{i}" for i in range(6)] + ["large-pp6"]:
        for sample in ("short.0.json", "batch.2.json", "long.2.json", "quality.json"):
            if not (worker / name / sample).is_file():
                raise ValueError(f"Missing baseline evidence: {name}/{sample}")


def norm_child(args):
    import torch
    from mirage_projection import errors
    torch.manual_seed(42)
    properties = torch.cuda.get_device_properties(0)
    if properties.major * 10 + properties.minor != args.target:
        raise ValueError("Allocated GPU does not match the declared target")
    args.output.mkdir(parents=True, exist_ok=False)
    library = ctypes.CDLL(str(args.library))
    function = library.gemma_norm_launch
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    function.restype = ctypes.c_int
    rows = []
    for hidden in (1536, 5376):
        x = torch.randn(6, hidden, device="cuda", dtype=torch.bfloat16)
        weight = (1 + .1 * torch.randn(hidden, device="cuda")).to(torch.bfloat16)
        inverse = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        native = (x.float() * inverse).to(torch.bfloat16) * weight
        reference = (x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-6))
        reference = reference.to(torch.bfloat16).double() * weight.double()
        for gemma in (0, 1):
            output = torch.empty_like(x)
            stream = torch.cuda.current_stream()
            code = function(x.data_ptr(), weight.data_ptr(), output.data_ptr(),
                            6, hidden, gemma, stream.cuda_stream)
            if code:
                raise RuntimeError(f"Mirage norm launch failed: CUDA error {code}")
            stream.synchronize()
            row = {"hidden": hidden, "gemma_rounding": bool(gemma),
                   "name": properties.name, "uuid": str(properties.uuid),
                   "native_bf16_mismatches": int((output != native).sum()),
                   "native_error": errors(native, reference), "candidate_error": errors(output, reference)}
            torch.save({"x": x.cpu(), "weight": weight.cpu(), "native": native.cpu(),
                        "candidate": output.cpu()}, args.output / f"{hidden}_{gemma}.pt")
            rows.append(row)
            if gemma:
                alternate = torch.cuda.Stream()
                alternate.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(alternate):
                    fresh = -x.clone()
                    changed = torch.empty_like(fresh)
                    code = function(fresh.data_ptr(), weight.data_ptr(), changed.data_ptr(),
                                    6, hidden, 1, alternate.cuda_stream)
                if code:
                    raise RuntimeError(f"Nondefault stream launch failed: CUDA error {code}")
                alternate.synchronize()
                row["fresh_stream_error"] = errors(changed, -reference)
                row["operation_screen_passed"] = all(
                    row[key]["relative_l2"] <= .01 and
                    row[key]["max_error_over_reference_rms"] <= .1
                    for key in ("candidate_error", "fresh_stream_error"))
            (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


def run(args):
    spec = json.loads(args.spec.read_text())
    for name, expected in spec["pins"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Runtime input changed: {name}")
    baseline_ready(Path(spec["baseline_job"]),
                   Path(spec["baseline_audit"]) if spec.get("baseline_audit") else None)
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 6 or any(not name.startswith("GPU-") for name in devices):
        raise ValueError("Reserve GPUs0–5 through the queue")
    args.output.mkdir(parents=True, exist_ok=False)
    for physical, target in ((0, 120), (2, 89)):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices[physical],
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MAX_JOBS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
               "PATH": spec["cuda_bin"] + os.pathsep + os.environ["PATH"],
               "PYTHONPATH": spec["torch_site"]}
        for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            env[key] = str(args.output / "cache" / f"gpu{physical}" / key)
        projection = args.output / f"gpu{physical}-projection"
        argv = [spec["python"], str(Path(__file__).with_name("mirage_projection.py")),
                "--target", str(target), "--output", str(projection)]
        with (args.output / f"gpu{physical}-projection.log").open("w") as log:
            subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=140)
        if not all(row["operation_screen_passed"] for row in json.loads((projection / "results.json").read_text())):
            raise ValueError("Projection numerical screen failed; retain and stop")
        norms = args.output / f"gpu{physical}-norm"
        argv = [spec["python"], str(Path(__file__).resolve()), "--norm-child", "--target", str(target),
                "--library", spec["norm_library"], "--output", str(norms)]
        with (args.output / f"gpu{physical}-norm.log").open("w") as log:
            subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
        if not all(row["operation_screen_passed"] for row in json.loads((norms / "results.json").read_text())
                   if row["gemma_rounding"]):
            raise ValueError("Norm numerical screen failed; retain and stop")
    (args.output / "completion.json").write_text(json.dumps({"scope": "Operation screens only; no model speed/quality qualification",
                                                            "operation_screens_passed": True}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--norm-child", action="store_true")
    parser.add_argument("--target", type=int)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    (norm_child if args.norm_child else run)(args)


if __name__ == "__main__":
    main()
