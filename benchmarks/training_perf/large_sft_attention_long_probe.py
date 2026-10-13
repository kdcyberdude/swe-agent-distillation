"""One leased GPU: synthetic 32K attention capacity and operation timing only.

Real 1,924-token fixtures supply represented BF16 RMS scales. This does not
replay real 32K inputs, evaluate numerical accuracy, or establish training MFU.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import statistics
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_native_attention_control_update1_capture_resume_20261009_v2/worker/control/native-attention-fixtures"
LENGTH = 32212
SPARSE_ROWS = 47
REPEATS = 3
GPU_UUIDS = {
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4", "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445", "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c", "GPU-1738707b-dfa6-96df-839a-a291d4272011",
}
SCALES = {
    "local": dict(manifest_sha256="b4c49b0f40a13bd1912f15cdfd568739b9c3e0f01d0264d15213ed21be27261d",
        Q=0.9491148242850241, K=0.13181949876336968, V=1.0000006344608825,
        gO=9.779985050644807e-6, gO_nonzero=9.782527617969875e-6),
    "global": dict(manifest_sha256="e6a9a23402f98522a587893221222276137669089213f44804ffe117806c7d87",
        Q=1.015597731472651, K=0.06152185636237879, V=0.9999972718136186,
        gO=1.3937193633742374e-5, gO_nonzero=1.394081697804738e-5),
}


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def geometry(kind, length=LENGTH):
    dimension, kv_heads, window = (256, 16, 1024) if kind == "local" else (512, 4, None)
    return dict(dimension=dimension, kv_heads=kv_heads, window=window,
        Q=[1, 32, length, dimension], K=[1, kv_heads, length, dimension],
        V=[1, kv_heads, length, dimension], gO=[1, length, 32, dimension])


def represented(torch, shape, scale, *, head_major):
    # Allocate the model's original sequence-major layout before QKV transpose.
    storage_shape = [shape[0], shape[2], shape[1], shape[3]] if head_major else shape
    value = torch.empty(storage_shape, device="cuda", dtype=torch.bfloat16).normal_(0, scale)
    return value.transpose(1, 2) if head_major else value


def outputs_finite(torch, outputs):
    # Limit validation temporaries; a full long Q mask alone is over500MiB.
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    for value in outputs:
        token_axis = max(range(value.ndim), key=lambda axis: value.shape[axis])
        for start in range(0, value.shape[token_axis], 256):
            part = value.narrow(token_axis, start, min(256, value.shape[token_axis] - start))
            if not bool(torch.isfinite(part).all()):
                return False
    return True


def output_bytes(outputs):
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    return sum(value.numel() * value.element_size() for value in outputs)


def run(args, report):
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.manual_seed(20261013)
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / properties.total_memory)
    source = HERE / "large_sft_attention.py"
    spec = importlib.util.spec_from_file_location("large_sft_long_candidate", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report.update(device=properties.name, total_GPU_bytes=properties.total_memory,
        torch=torch.__version__, source_sha256={str(p): sha(p) for p in (Path(__file__), source)})
    report["arithmetic_flags"] = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        TF32=torch.backends.cuda.matmul.allow_tf32,
        BF16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        FP16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)

    def budget():
        if torch.cuda.max_memory_reserved() > 12 * 2**30:
            raise MemoryError("12GiB GPU reserved-memory budget")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
            raise MemoryError("4GiB host RSS budget")

    for kind in (["local", "global"] if args.kind == "both" else [args.kind]):
        manifest = FIXTURES / (kind + ".json")
        if sha(manifest) != SCALES[kind]["manifest_sha256"]:
            raise ValueError("Real scale-source fixture metadata changed")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        shape = geometry(kind)
        backend = module.create(torch, enabled=True)
        row = dict(kind=kind, geometry=shape, scale_source_manifest=str(manifest),
            scale_source=SCALES[kind], phases=[], incoming_cases={},
            clean_start_allocated_bytes=torch.cuda.memory_allocated(),
            clean_start_reserved_bytes=torch.cuda.memory_reserved())
        report["cases"].append(row)
        q, k, v = (represented(torch, shape[name], SCALES[kind][name], head_major=True) for name in ("Q", "K", "V"))
        incoming = represented(torch, shape["gO"], SCALES[kind]["gO"], head_major=False)
        torch.cuda.synchronize()
        row["input_tensor_bytes"] = output_bytes((q, k, v, incoming))
        row["input_strides"] = {name: list(value.stride()) for name, value in zip(("Q", "K", "V", "gO"), (q, k, v, incoming))}
        row["input_only_allocated_bytes"] = torch.cuda.memory_allocated()
        row["input_only_reserved_bytes"] = torch.cuda.memory_reserved()
        row["represented_RMS_strided_sample"] = {
            name: float(value[:, :, ::257].float().square().mean().sqrt())
            for name, value in (("Q", q), ("K", k), ("V", v))}
        row["represented_RMS_strided_sample"]["gO_dense"] = float(incoming[:, ::257].float().square().mean().sqrt())

        def measure(label, function, *, finite_check=False):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            phase = dict(label=label, allocated_before_bytes=torch.cuda.memory_allocated(),
                reserved_before_bytes=torch.cuda.memory_reserved())
            row["phases"].append(phase)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start = time.monotonic()
            begin.record()
            try:
                output = function()
                end.record()
                torch.cuda.synchronize()
                phase.update(host_seconds=time.monotonic() - start, cuda_seconds=begin.elapsed_time(end) / 1000,
                    output_bytes=output_bytes(output))
            finally:
                phase.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), allocated_after_bytes=torch.cuda.memory_allocated())
            phase["peak_increment_allocated_bytes"] = phase["peak_allocated_bytes"] - phase["allocated_before_bytes"]
            phase["temporary_bytes_lower_bound"] = max(0, phase["peak_increment_allocated_bytes"] - phase["output_bytes"])
            if finite_check:
                phase["finite"] = outputs_finite(torch, output)
                if not phase["finite"]:
                    raise FloatingPointError(label + " produced a nonfinite tensor")
            del output
            budget()

        measure("forward_warmup", lambda: backend.forward(q, k, v, shape["window"]), finite_check=True)
        for repeat in range(REPEATS):
            measure("forward_timed", lambda: backend.forward(q, k, v, shape["window"]))
        for mode in ("dense", "sparse_tail47"):
            if mode != "dense":
                incoming.zero_()
                incoming[:, -SPARSE_ROWS:].normal_(0, SCALES[kind]["gO_nonzero"])
                torch.cuda.synchronize()
            row["incoming_cases"][mode] = dict(nonzero_token_rows=LENGTH if mode == "dense" else SPARSE_ROWS,
                constructed_support="all tokens" if mode == "dense" else "last47 tokens only; synthetic")
            measure(mode + "_vjp_warmup", lambda: backend.vjp(q, k, v, incoming, shape["window"]), finite_check=True)
            for repeat in range(REPEATS):
                measure(mode + "_vjp_timed", lambda: backend.vjp(q, k, v, incoming, shape["window"]))
        labels = ["forward_timed", "dense_vjp_timed", "sparse_tail47_vjp_timed"]
        row["medians"] = {label: {clock: statistics.median(phase[clock] for phase in row["phases"] if phase["label"] == label)
            for clock in ("host_seconds", "cuda_seconds")} for label in labels}
        row["peak_allocated_bytes"] = max(phase["peak_allocated_bytes"] for phase in row["phases"])
        row["peak_reserved_bytes"] = max(phase["peak_reserved_bytes"] for phase in row["phases"])
        row["temporary_bytes_lower_bound"] = max(phase["temporary_bytes_lower_bound"] for phase in row["phases"])
        row["ledger"] = backend.ledger
        row["finite_screen_pass"] = all(phase.get("finite", True) for phase in row["phases"])
        del q, k, v, incoming, backend
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        row["after_release_allocated_bytes"] = torch.cuda.memory_allocated()
        row["after_release_reserved_bytes"] = torch.cuda.memory_reserved()
        print(json.dumps(dict(kind=kind, medians=row["medians"], peak_allocated_bytes=row["peak_allocated_bytes"],
            peak_reserved_bytes=row["peak_reserved_bytes"])), flush=True)
    report["capacity_finite_screen_pass"] = all(row["finite_screen_pass"] for row in report["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("local", "global", "both"), default="both")
    args = parser.parse_args()
    if not args.run or os.environ.get("CUDA_VISIBLE_DEVICES") not in GPU_UUIDS:
        parser.error("--run and exactly one parent-leased GPU UUID from physical GPUs0–5 are required")
    if args.output.exists():
        parser.error("Output exists; retain previous receipts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    report = dict(schema="large_sft_synthetic32k_attention_v1", cases=[], GPU_UUID=os.environ["CUDA_VISIBLE_DEVICES"],
        length=LENGTH, seed=20261013, timing_repeats=REPEATS, numerical_qualified=False,
        training_quality_qualified=False, whole_model_fit_qualified=False, sustained_MFU=None,
        budget=dict(seconds=120, CPU_threads=4, host_RSS_bytes=4 * 2**30, GPU_reserved_bytes=12 * 2**30),
        scope="Synthetic represented BF16 capacity/timing; warmup finite checks and three warmed samples. VJP includes recomputed forward. No real32K throughput, native speedup or MFU claim.",
        memory_scope="Separate kind allocator peaks include persistent QKV/dO and returned tensors. Temporary lower bound subtracts inputs and all returned bytes; exact workspace liveness and whole-model incremental cost remain unknown.")
    print(json.dumps(dict(budget=report["budget"], length=LENGTH, kind=args.kind)), flush=True)
    start = time.monotonic()
    def timeout(_signal, _frame):
        raise TimeoutError("120-second attention operation budget exhausted")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(120)
    try:
        run(args, report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        signal.alarm(0)
        report["wall_seconds"] = time.monotonic() - start
        report["peak_host_RSS_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
