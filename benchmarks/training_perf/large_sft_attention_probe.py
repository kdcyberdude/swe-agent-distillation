"""Bounded real-input attention screen; run only under a parent-owned GPU lease.

The retained 1,924-token cohort is a numerical and operation-speed diagnostic.
It cannot establish 32K training speed, sustained MFU, or training quality.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JOBS = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs"
FIXTURES = JOBS / "sft31_current_native_attention_control_update1_capture_resume_20261009_v2/worker/control/native-attention-fixtures"
REFERENCES = JOBS / "sft31_current_native_attention_GPU_accum_FP32_operation_resume_20261009_v3/worker"
REFERENCE_SHA = {
    "local": "2fbf97c3b2de591b66389c1253f6269e15e8e96275967da0e27056d31e3864dd",
    "global": "67df7e9675b928929f61338e4308bcebbe2f348c438fdf461aa16f96ccbe997b",
}
GPU_UUIDS = {
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445",
    "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
}
POLICY = {
    "relative_L2_max": {"Y": 0.01, "gQ": 0.02, "gK": 0.02, "gV": 0.02},
    "max_absolute_over_RMS_max": 0.25,
    "significant_outlier": "abs(error) > 0.05*reference_RMS + 0.02*abs(reference)",
    "FP32_oracle_relative_L2_max": {"Y": 0.0001, "gQ": 0.001, "gK": 0.001, "gV": 0.001},
    "FP32_oracle_max_absolute_over_RMS_max": 0.01,
    "finite_required": True,
    "one_key_zero_gradient_allowance": "4*gamma_D*sum(abs(dO*V)) propagated through abs(K) for dQ and sum_heads(abs(Q)) for dK; gamma_D=D*FP32eps/(1-D*FP32eps)",
    "scope": "Provisional BF16 operation screen; full-model quality remains unqualified.",
    "basis": "BF16 unit roundoff is1/256; norm bounds admit2.56u forward/5.12u backward for probability,dS,output,GQA rounding. This is a screen, not an error theorem. Significant outliers require separate review. Near-zero rows are RMS-conditioned.",
}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def errors(torch, actual, reference, component, *, oracle=False):
    """Norms, row distributions and outliers on the same represented inputs."""
    if actual.shape != reference.shape:
        raise ValueError("Reference geometry differs")
    width = actual.shape[-1]
    x = actual.reshape(-1, width).double()
    y = reference.reshape(-1, width).double()
    delta = x - y
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    norm = y.norm()
    rms = norm / math.sqrt(y.numel())
    tiny = torch.finfo(torch.float64).tiny
    relative = float(delta.norm() / norm.clamp_min(tiny))
    row_norm = y.norm(dim=-1)
    row_relative = delta.norm(dim=-1) / row_norm.clamp_min(0.1 * float(rms) * math.sqrt(width) + tiny)
    limit = 0.02 * y.abs() + 0.05 * rms
    bad = delta.abs() > limit
    zero_bad = ((y == 0).all(-1) & (x != 0).any(-1))
    witnesses = []
    for flat in (delta.abs() / limit.clamp_min(tiny)).flatten().topk(min(32, delta.numel())).indices.tolist():
        row, column = divmod(flat, width)
        witnesses.append(dict(row=row, column=column, actual=float(x[row, column]),
            reference=float(y[row, column]), limit=float(limit[row, column])))
    coordinate_failures = int(bad.sum())
    zero_failures = int(zero_bad.sum())
    maximum_RMS = float(delta.abs().max() / rms.clamp_min(tiny))
    prefix = "FP32_oracle_" if oracle else ""
    quantile_stride = max(1, math.ceil(delta.numel() / 2**20))
    return dict(finite=finite, relative_L2=relative, max_absolute=float(delta.abs().max()),
        max_absolute_over_RMS=maximum_RMS,
        reference_RMS=float(rms), row_relative_L2_quantiles=[float(v) for v in torch.quantile(
            row_relative, torch.tensor([0.5, 0.95, 0.99, 1.0], device=x.device, dtype=torch.float64))],
        absolute_over_RMS_quantiles=[float(v) for v in torch.quantile(
            delta.flatten()[::quantile_stride].abs() / rms.clamp_min(tiny),
            torch.tensor([0.5, 0.9, 0.99, 0.999, 1.0], device=x.device, dtype=torch.float64))],
        coordinate_quantile_stride=quantile_stride,
        significant_outlier_count=coordinate_failures,
        exact_zero_row_leakage_count=zero_failures, worst32_coordinates=witnesses,
        passed=finite and relative <= POLICY[prefix + "relative_L2_max"][component]
            and maximum_RMS <= POLICY[prefix + "max_absolute_over_RMS_max"])


def fp64_samples(torch, q, k, v, incoming, window):
    """Full causal/local expression; sample endpoints, not truncated contexts.

    Every query contributes to each selected dK/dV row, and every legal key
    contributes to each selected Y/dQ row. Only first/last KV groups are sampled.
    """
    length, dim = q.shape[2:]
    positions = sorted({0, 1, 30, 370, 720, 1023, 1024, length // 2, length - 2, length - 1})
    positions = [p for p in positions if 0 <= p < length]
    index = torch.tensor(positions, device=q.device)
    groups = q.shape[1] // k.shape[1]
    kv_heads = sorted({0, k.shape[1] - 1})
    heads = [head for kv in kv_heads for head in range(kv * groups, (kv + 1) * groups)]
    result = {name: [] for name in ("Y", "gQ", "gK", "gV")}
    rows = torch.arange(length, device=q.device)
    mask = rows[None, :] > rows[:, None]
    if window is not None:
        mask |= rows[None, :] < rows[:, None] - window + 1
    for kv in kv_heads:
        key, value = k[0, kv].double(), v[0, kv].double()
        dk = torch.zeros((len(positions), dim), device=q.device, dtype=torch.float64)
        dv = torch.zeros_like(dk)
        for head in range(kv * groups, (kv + 1) * groups):
            query, grad = q[0, head].double(), incoming[0, :, head].double()
            score = (query @ key.T).masked_fill_(mask, -float("inf"))
            probability = score.softmax(-1)
            dp = grad @ value.T
            ds = probability * (dp - (dp * probability).sum(-1, keepdim=True))
            result["Y"].append(probability[index] @ value)
            result["gQ"].append(ds[index] @ key)
            dk += ds[:, index].T @ query
            dv += probability[:, index].T @ grad
        result["gK"].append(dk)
        result["gV"].append(dv)
    return ({name: torch.stack(values) for name, values in result.items()},
            dict(query_heads=heads, kv_heads=kv_heads, positions=positions))


def select_samples(value, name, selection):
    positions = selection["positions"]
    if name == "Y":
        return value[0].transpose(0, 1)[selection["query_heads"]][:, positions]
    heads = selection["query_heads"] if name == "gQ" else selection["kv_heads"]
    return value[0, heads][:, positions]


def run(args, report):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    # The retained training binding enables strict determinism inside attention.
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    native_path = HERE / "research/baseline32k-large-attention-fused-op-integration-v1.py"
    sys.path.insert(0, str(native_path.parent))
    native = load_module(native_path, "large_sft_retained_native").backend(torch, False)
    candidate_path = HERE / "large_sft_attention.py"
    candidate = load_module(candidate_path, "large_sft_candidate").create(torch, enabled=True)
    report.update(device=torch.cuda.get_device_name(), torch=torch.__version__, attention_flags=candidate.flags(),
        source_sha256={str(p): sha(p) for p in (Path(__file__), native_path, candidate_path)})

    def budget():
        if torch.cuda.max_memory_reserved() > 12 * 2**30:
            raise MemoryError("12GiB GPU reserved-memory budget")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 8 * 2**30:
            raise MemoryError("8GiB host RSS budget")

    def timed(function):
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.monotonic()
        begin.record()
        value = function()
        end.record()
        torch.cuda.synchronize()
        budget()
        return value, dict(host_seconds=time.monotonic() - start, cuda_seconds=begin.elapsed_time(end) / 1000)

    for kind in (["local", "global"] if args.kind == "both" else [args.kind]):
        manifest_path = FIXTURES / (kind + ".json")
        manifest = json.loads(manifest_path.read_text())
        payload = Path(manifest["payload"]["path"])
        reference_path = REFERENCES / (kind + "-FP32-reference.safetensors")
        if sha(payload) != manifest["payload"]["sha256"] or sha(reference_path) != REFERENCE_SHA[kind]:
            raise ValueError("Retained fixture/reference identity changed")
        cpu = load_file(str(payload))
        inputs = []
        for name in ("Q", "K", "V", "gO"):
            meta = manifest["tensors"][name]
            tensor = torch.empty_strided(meta["shape"], meta["stride"], device="cuda", dtype=torch.bfloat16)
            tensor.copy_(cpu[name])
            inputs.append(tensor)
        del cpu
        q, k, v, incoming = inputs
        if not all(bool(torch.isfinite(x).all()) for x in inputs) or not bool(incoming.count_nonzero()):
            raise ValueError("Finite real QKV and nonzero incoming gradient required")
        window = manifest["window"]
        row = dict(kind=kind, length=q.shape[2], head_dim=q.shape[-1], window=window,
            manifest=str(manifest_path), manifest_sha256=sha(manifest_path),
            payload_sha256=manifest["payload"]["sha256"], reference_sha256=REFERENCE_SHA[kind],
            phases={}, comparisons={})
        report["cases"].append(row)
        actual = {}
        for label, backend in (("native", native), ("candidate", candidate)):
            y, row["phases"][label + "_first_forward"] = timed(lambda: backend.forward(q, k, v, window))
            gradients, row["phases"][label + "_first_vjp"] = timed(lambda: backend.vjp(q, k, v, incoming, window))
            actual[label] = dict(zip(("Y", "gQ", "gK", "gV"), (y, *gradients)))
        reference = load_file(str(reference_path), device="cuda")
        fp64, selection = fp64_samples(torch, q, k, v, incoming, window)
        row["FP64_selection"] = selection
        row["reference_FP32_to_FP64"] = {name: errors(torch, select_samples(reference[name], name, selection), fp64[name], name, oracle=True)
            for name in reference}
        for label, outputs in actual.items():
            row["comparisons"][label] = {name: dict(to_FP32=errors(torch, value, reference[name], name),
                to_FP64=errors(torch, select_samples(value, name, selection), fp64[name], name)) for name, value in outputs.items()}
        row["candidate_screen_pass"] = all(metrics[scope]["passed"] for metrics in row["comparisons"]["candidate"].values()
            for scope in ("to_FP32", "to_FP64"))
        row["sampled_FP32_oracle_pass"] = all(metrics["passed"] for metrics in row["reference_FP32_to_FP64"].values())
        row["candidate_outlier_review_required"] = any(metrics[scope]["significant_outlier_count"]
            for metrics in row["comparisons"]["candidate"].values() for scope in ("to_FP32", "to_FP64"))
        del actual, reference, fp64, outputs, y, gradients
        zero_gradients, row["phases"]["candidate_zero_VJP"] = timed(
            lambda: candidate.vjp(q, k, v, torch.zeros_like(incoming), window))
        row["zero_incoming_exact_zero_gradients"] = all(not bool(grad.count_nonzero()) for grad in zero_gradients)
        row["candidate_screen_pass"] &= row["sampled_FP32_oracle_pass"] and row["zero_incoming_exact_zero_gradients"]
        del zero_gradients
        one_q, one_k, one_v = (tensor[:, :, :1] for tensor in (q, k, v))
        one_go = incoming[:, -1:].contiguous()
        one_y = candidate.forward(one_q, one_k, one_v, window)
        one_grads = candidate.vjp(one_q, one_k, one_v, one_go, window)
        groups = q.shape[1] // k.shape[1]
        expected_v = one_v.repeat_interleave(groups, dim=1).transpose(1, 2)
        expected_dv = one_go.float().reshape(1, 1, k.shape[1], groups, q.shape[-1]).sum(3).transpose(1, 2).to(one_v.dtype)
        dim_eps = q.shape[-1] * torch.finfo(torch.float32).eps
        ds_bound = 4 * dim_eps / (1 - dim_eps) * (one_go.float() * expected_v.float()).abs().sum(-1)
        ds_bound = ds_bound.transpose(1, 2).unsqueeze(-1)
        dq_bound = ds_bound * one_k.repeat_interleave(groups, dim=1).float().abs()
        dk_bound = (ds_bound * one_q.float().abs()).reshape(1, k.shape[1], groups, 1, q.shape[-1]).sum(2)
        row["one_key_zero_gradient_leakage"] = dict(dQ_max_absolute=float(one_grads[0].abs().max()),
            dK_max_absolute=float(one_grads[1].abs().max()),
            dQ_allowance_max=float(dq_bound.max()), dK_allowance_max=float(dk_bound.max()))
        row["one_key_semantics_pass"] = bool(torch.equal(one_y, expected_v)
            and (one_grads[0].float().abs() <= dq_bound).all()
            and (one_grads[1].float().abs() <= dk_bound).all()
            and torch.equal(one_grads[2], expected_dv))
        row["candidate_screen_pass"] &= row["one_key_semantics_pass"]
        del one_q, one_k, one_v, one_go, one_y, one_grads, expected_v, expected_dv, ds_bound, dq_bound, dk_bound
        for label, backend in (("native", native), ("candidate", candidate)):
            value, row["phases"][label + "_warm_forward"] = timed(lambda: backend.forward(q, k, v, window))
            del value
            value, row["phases"][label + "_warm_vjp"] = timed(lambda: backend.vjp(q, k, v, incoming, window))
            del value
        row["provisional_FW_VJP_speedup"] = sum(row["phases"]["native_warm_" + phase]["cuda_seconds"] for phase in ("forward", "vjp")) / sum(
            row["phases"]["candidate_warm_" + phase]["cuda_seconds"] for phase in ("forward", "vjp"))
        row["peak_GPU_reserved_bytes"] = torch.cuda.max_memory_reserved()
        budget()
        del inputs, q, k, v, incoming, tensor
        torch.cuda.empty_cache()
        print(json.dumps(dict(kind=kind, candidate_screen_pass=row["candidate_screen_pass"],
            provisional_FW_VJP_speedup=row["provisional_FW_VJP_speedup"])), flush=True)
    report["operation_screen_pass"] = all(row["candidate_screen_pass"] for row in report["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("local", "global", "both"), default="both")
    parser.add_argument("--timeout-seconds", type=int, default=300, choices=range(120, 301), metavar="120..300")
    args = parser.parse_args()
    if not args.run or os.environ.get("CUDA_VISIBLE_DEVICES") not in GPU_UUIDS:
        parser.error("--run and exactly one parent-leased GPU UUID from physical GPUs0–5 are required")
    if args.output.exists():
        parser.error("Output already exists; retain prior receipts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(schema="large_sft_attention_operation_v1", policy=POLICY, cases=[],
        cohort="real retained1924-token operation; not32K training", performance_qualified=False,
        training_quality_qualified=False, sustained_MFU=None, GPU_UUID=os.environ["CUDA_VISIBLE_DEVICES"])
    print(json.dumps(dict(policy=POLICY, budget_seconds=args.timeout_seconds)), flush=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    start = time.monotonic()
    def timeout(_signal, _frame):
        raise TimeoutError("Operation time budget exhausted")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.timeout_seconds)
    try:
        run(args, report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        signal.alarm(0)
        report["wall_seconds"] = time.monotonic() - start
        report["peak_host_RSS_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        def finite_json(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {key: finite_json(item) for key, item in value.items()}
            if isinstance(value, list):
                return [finite_json(item) for item in value]
            return value
        args.output.write_text(json.dumps(finite_json(report), indent=2, allow_nan=False) + "\n")
    if not report.get("operation_screen_pass"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
