"""Parent-leased, bounded local chunked Flash diagnostic; never training qualification."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import time

import large_sft_attention_probe as oracle
import large_sft_attention_long_probe as long_probe
import large_sft_local_chunked as candidate
import large_sft_attention as original

HERE = Path(__file__).resolve().parent
POLICY = dict(relative_L2_max=dict(Y=0.01, gQ=0.02, gK=0.02, gV=0.02),
    representation_excess_diagnostic_ceiling_RMS=0.25,
    significant_outlier="abs(error)>0.05*reference_RMS+0.02*abs(reference)",
    gate="finite and norm only; coordinate adjudication pending",
    qualification="provisional operation diagnosis; not training qualification")


def metrics(torch, actual, reference, component):
    x, y = actual.double(), reference.double()
    delta = (x - y).abs()
    floor = (reference.to(torch.bfloat16).double() - y).abs()
    rms = y.square().mean().sqrt()
    threshold = 0.05 * rms + 0.02 * y.abs()
    denominator = y.norm().clamp_min(torch.finfo(torch.float64).tiny)
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    relative = float(delta.norm() / denominator)
    return dict(finite=finite, relative_L2=relative,
        nearest_BF16_reference_relative_L2=float(floor.norm() / denominator),
        reference_RMS=float(rms), max_absolute=float(delta.max()),
        max_absolute_over_RMS=float(delta.max() / rms.clamp_min(torch.finfo(torch.float64).tiny)),
        representation_floor_max_absolute=float(floor.max()),
        max_representation_excess_over_RMS=float((delta - floor).clamp_min(0).max() / rms.clamp_min(torch.finfo(torch.float64).tiny)),
        significant_outliers_raw=int((delta > threshold).sum()),
        significant_outliers_excess_over_floor=int(((delta - floor).clamp_min(0) > threshold).sum()),
        norm_finite_screen_pass=finite and relative <= POLICY["relative_L2_max"][component])


def singleton_incoming(torch, incoming):
    support = incoming.ne(0).flatten(2).any(2).flatten()
    if not bool(support.any()):
        raise ValueError("Singleton requires a nonzero incoming row")
    index = int(support.to(torch.int64).argmax())
    selected = incoming[:, index:index + 1].contiguous()
    if not bool(selected.count_nonzero()):
        raise ValueError("Selected singleton incoming is zero")
    return index, selected


def run(report):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    report.update(torch=torch.__version__, device=torch.cuda.get_device_name(),
        source_sha256={str(p): oracle.sha(p) for p in (Path(__file__), Path(candidate.__file__),
            Path(original.__file__), Path(oracle.__file__), Path(long_probe.__file__))})

    def budget():
        if torch.cuda.max_memory_reserved() > 12 * 2**30:
            raise MemoryError("12GiB GPU reserved budget")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
            raise MemoryError("4GiB host RSS budget")

    def measure(phases, label, function, finite=False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        out = function()
        end.record()
        torch.cuda.synchronize()
        row = dict(label=label, cuda_seconds=begin.elapsed_time(end) / 1000,
            host_seconds=time.monotonic() - start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
        phases.append(row)
        if finite:
            row["finite"] = long_probe.outputs_finite(torch, out)
            if not row["finite"]:
                raise FloatingPointError(label)
        budget()
        return out

    manifest_path = oracle.FIXTURES / "local.json"
    manifest = json.loads(manifest_path.read_text())
    payload = Path(manifest["payload"]["path"])
    reference_path = oracle.REFERENCES / "local-FP32-reference.safetensors"
    if oracle.sha(payload) != manifest["payload"]["sha256"] or oracle.sha(reference_path) != oracle.REFERENCE_SHA["local"]:
        raise ValueError("Retained inputs/reference identity changed")
    cpu = load_file(str(payload))
    inputs = []
    for name in ("Q", "K", "V", "gO"):
        meta = manifest["tensors"][name]
        t = torch.empty_strided(meta["shape"], meta["stride"], dtype=torch.bfloat16, device="cuda")
        inputs.append(t.copy_(cpu[name]))
    del cpu, t
    q, k, v, incoming = inputs
    provider = candidate.create(torch, enabled=True)
    provider.validate(q, k, v, incoming, 1024)
    report["flags"] = provider.flags()
    row = dict(length=q.shape[2], chunk_size=512, manifest_sha256=oracle.sha(manifest_path),
        payload_sha256=manifest["payload"]["sha256"], reference_sha256=oracle.sha(reference_path),
        phases=[], comparisons={})
    report["retained1924"] = row
    actual = {}
    for label, fw, bw in (
        ("chunked512", lambda: candidate._forward(torch, q, k, v, 512),
         lambda: candidate._vjp(torch, q, k, v, incoming, 512)),
        ("unchunked_flash", lambda: original._flash(torch, q, k, v),
         lambda: original._flash(torch, q, k, v, incoming))):
        y = measure(row["phases"], label + "_forward", fw, True)
        gradients = measure(row["phases"], label + "_vjp", bw, True)
        actual[label] = dict(zip(("Y", "gQ", "gK", "gV"), (y, *gradients)))
    reference = load_file(str(reference_path), device="cuda")
    for label, tensors in actual.items():
        row["comparisons"][label + "_to_FP32"] = {name: metrics(torch, value, reference[name], name)
            for name, value in tensors.items()}
    row["comparisons"]["chunked_to_unchunked"] = {name: metrics(torch, value, actual["unchunked_flash"][name], name)
        for name, value in actual["chunked512"].items()}
    fp64, selection = oracle.fp64_samples(torch, q, k, v, incoming, 1024)
    row["FP64_selection"] = selection
    for label, tensors in (*actual.items(), ("FP32_reference", reference)):
        row["comparisons"][label + "_to_sampled_FP64"] = {
            name: metrics(torch, oracle.select_samples(value, name, selection), fp64[name], name)
            for name, value in tensors.items()}
    row["norm_finite_screen_pass"] = all(m["norm_finite_screen_pass"]
        for key in ("chunked512_to_FP32", "chunked512_to_sampled_FP64")
        for m in row["comparisons"][key].values())
    del actual, reference, fp64, tensors, y, gradients
    index, one_go = singleton_incoming(torch, incoming)
    one_q, one_k, one_v = (t[:, :, :1] for t in (q, k, v))
    one_y = provider.forward(one_q, one_k, one_v, 1024)
    one_grad = provider.vjp(one_q, one_k, one_v, one_go, 1024)
    expected_y = one_v.repeat_interleave(2, dim=1).transpose(1, 2)
    expected_dv = one_go.float().reshape(1, 1, 16, 2, 256).sum(3).transpose(1, 2).to(v.dtype)
    eps = 256 * torch.finfo(torch.float32).eps
    ds_bound = (4 * eps / (1 - eps) * (one_go.float() * expected_y.float()).abs().sum(-1)).transpose(1, 2).unsqueeze(-1)
    dq_bound = ds_bound * one_k.repeat_interleave(2, dim=1).float().abs()
    dk_bound = (ds_bound * one_q.float().abs()).reshape(1, 16, 2, 1, 256).sum(2)
    row["singleton"] = dict(incoming_source_row=index, incoming_nonzero=int(one_go.count_nonzero()),
        forward_exact=bool(torch.equal(one_y, expected_y)), dv_exact=bool(torch.equal(one_grad[2], expected_dv)),
        dq_within_FP32_roundoff_bound=bool((one_grad[0].float().abs() <= dq_bound).all()),
        dk_within_FP32_roundoff_bound=bool((one_grad[1].float().abs() <= dk_bound).all()),
        dq_max_absolute=float(one_grad[0].abs().max()), dk_max_absolute=float(one_grad[1].abs().max()))
    del inputs, q, k, v, incoming, one_q, one_k, one_v, one_go, one_y, one_grad, expected_y, expected_dv, ds_bound, dq_bound, dk_bound
    torch.cuda.empty_cache()
    if oracle.sha(manifest_path) != long_probe.SCALES["local"]["manifest_sha256"]:
        raise ValueError("Synthetic scale-source manifest changed")
    torch.cuda.manual_seed(20261013)
    shape, scales = long_probe.geometry("local"), long_probe.SCALES["local"]
    q, k, v = (long_probe.represented(torch, shape[name], scales[name], head_major=True) for name in ("Q", "K", "V"))
    incoming = long_probe.represented(torch, shape["gO"], scales["gO"], head_major=False)
    row = dict(length=32212, chunk_size=4096, seed=20261013, scale_source=scales, phases=[],
        scope="Synthetic capacity/timing only; no real32K numerical or training claim")
    report["synthetic32212"] = row
    for mode in ("forward", "dense_vjp", "sparse_tail47_vjp"):
        if mode == "sparse_tail47_vjp":
            incoming.zero_()
            incoming[:, -47:].normal_(0, scales["gO_nonzero"])
        function = (lambda: provider.forward(q, k, v, 1024)) if mode == "forward" else (lambda: provider.vjp(q, k, v, incoming, 1024))
        out = measure(row["phases"], mode + "_warmup", function, True)
        del out
        for repeat in range(2):
            out = measure(row["phases"], mode + "_timed", function)
            del out
    row["median_cuda_seconds"] = {mode: statistics.median(p["cuda_seconds"] for p in row["phases"] if p["label"] == mode + "_timed")
        for mode in ("forward", "dense_vjp", "sparse_tail47_vjp")}
    report["operation_norm_finite_screen_pass"] = report["retained1924"]["norm_finite_screen_pass"]
    report["coordinate_adjudication_pending"] = True
    budget()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run or os.environ.get("CUDA_VISIBLE_DEVICES") not in oracle.GPU_UUIDS:
        parser.error("--run and one parent-leased GPU0–5 UUID required")
    if args.output.exists():
        parser.error("Retain existing receipt; choose new output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    report = dict(schema="large_sft_local_chunked_diagnostic_v1", policy=POLICY,
        GPU_UUID=os.environ["CUDA_VISIBLE_DEVICES"], numerical_qualified=False,
        training_quality_qualified=False, performance_qualified=False,
        budget=dict(seconds=180, CPU_threads=2, host_RSS_bytes=4 * 2**30, GPU_reserved_bytes=12 * 2**30))
    def timeout(_signal, _frame):
        raise TimeoutError("180-second diagnostic ceiling")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    start = time.monotonic()
    try:
        run(report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        signal.alarm(0)
        report["wall_seconds"] = time.monotonic() - start
        report["peak_host_RSS_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        def clean(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {key: clean(item) for key, item in value.items()}
            if isinstance(value, list):
                return [clean(item) for item in value]
            return value
        args.output.write_text(json.dumps(clean(report), indent=2, allow_nan=False) + "\n")
    if not report.get("operation_norm_finite_screen_pass"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
