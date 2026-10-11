"""One bounded FW/input-VJP comparison; root supplies admitted real CUDA inputs.

No fixture acquisition, scheduling, authority issuance or eager framework import.
This callable is an operation screen, not a training or 600-second MFU result.
"""
import hashlib
import importlib.util
import math
import statistics
import time
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "sft31-current-first-local-attention-reference-resume-20261011-reference-v1.py"
REFERENCE_SHA = "e60fc989488b22fa204f66b7e3ff5bee482ae4efeff295a72385af3aa4fcfbae"
POLICY = {
    "relative_L2_max": 0.005, "row_relative_L2_max": 0.01,
    "BF16_ULP_allowance": 2, "FP32_eps_RMS_allowance": 32,
    "coordinate_failures_max": 0, "row_failures_max": 0,
    "finite_required": True, "FP32_oracle_error_certified": False,
    "scope": "Historical diagnostic policy, not independently earned full-model tolerances.",
}
LIMITS = {
    "root_queue_timeout_seconds": 240, "worker_timeout_seconds": 180,
    "GPU_peak_reserved_bytes": 22 * 1024**3,
    "root_fixture_capture_separate": True, "fixture_CUDA_bytes_max": 5 * 1024**3,
    "root_host_RAM_bytes_max": 8 * 1024**3, "timed_repeats": 2,
    "GPU_allocation": "Default controlled reservation 0-5; one explicitly leased compute card. Physical6 excluded.",
}


def candidate():
    path = HERE / "baseline32k-large-attention-fused-op-candidate-v1.py"
    spec = importlib.util.spec_from_file_location("private_global_KV_operation_candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference():
    raw = REFERENCE.read_bytes()
    if len(raw) > 32768 or hashlib.sha256(raw).hexdigest() != REFERENCE_SHA:
        raise ValueError("Frozen FP32 ideal reference")
    source = raw.decode()
    # Smaller query tiles bound the FP32 planes at 32K. This preserves the ideal
    # expression; KV summation partition/order is diagnostic, not bit-identical.
    seams = (("reversed(range(0, length, 1024))", "reversed(range(0, length, 256))"),
             ("end = min(start + 1024, length)", "end = min(start + 256, length)"))
    changed = source
    for old, new in seams:
        if changed.count(old) != 1:
            raise ValueError("One exact bounded-reference query seam")
        changed = changed.replace(old, new, 1)
    inverse = changed
    for old, new in reversed(seams):
        inverse = inverse.replace(new, old, 1)
    if inverse != source:
        raise ValueError("Whole reference inverse")
    module = ModuleType("private_FP32_global_query256_reference")
    exec(compile(changed, str(REFERENCE) + ":query256", "exec"), module.__dict__)
    return module


def fixture_gate(receipt, length):
    if (receipt.get("actual_retained_workload") is not True or
            receipt.get("represented_dtype") != "BF16" or receipt.get("length") != length or
            receipt.get("window") is not None or receipt.get("query_scale") != 1 or
            receipt.get("core_sha256") != candidate().CORE_SHA):
        raise ValueError("Root-retained actual current global 32K fixture required; synthetic fit is insufficient")
    names = {"q", "k", "v", "incoming"}
    if set(receipt.get("tensor_sha256", {})) != names:
        raise ValueError("All four represented input identities required")
    for digest in receipt["tensor_sha256"].values():
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Root-earned represented input SHA256")
    ref = receipt.get("capture_evidence", {})
    path = Path(ref.get("path", ""))
    if not path.is_absolute() or not path.is_file() or path.stat().st_size > 1024**2:
        raise ValueError("Compact actual capture receipt path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref.get("sha256"):
        raise ValueError("Actual capture receipt pin")


def errors(torch, observed, ref):
    """Same predeclared FP32 diagnostic policy, bounded 128-row workspaces."""
    if observed.shape != ref.shape or observed.shape[-1] != 512:
        raise ValueError("Same output geometry")
    a, b = observed.reshape(-1, 512), ref.reshape(-1, 512)
    norm2 = error2 = 0.0
    finite = True
    maximum = 0.0
    for start in range(0, a.shape[0], 128):
        x, y = a[start:start+128].float(), b[start:start+128].float()
        delta = x-y
        finite &= bool(torch.isfinite(x).all().item() and torch.isfinite(y).all().item())
        norm2 += float(y.square().sum().item())
        error2 += float(delta.square().sum().item())
        maximum = max(maximum, float(delta.abs().max().item()))
    finite &= math.isfinite(norm2) and math.isfinite(error2)
    rms = math.sqrt(norm2 / ref.numel())
    eps = torch.finfo(torch.float32).eps
    floor = 32 * eps * rms
    coordinate_failures = row_failures = zero_nonzero = 0
    outliers = []
    for start in range(0, a.shape[0], 128):
        x, y = a[start:start+128].float(), b[start:start+128].float()
        delta = x-y
        rounded = y.to(torch.bfloat16)
        finite &= bool(torch.isfinite(rounded).all().item())
        ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).float()-rounded.float()).abs()
        limit = 2*ulp+floor
        bad = delta.abs() > limit
        coordinate_failures += int(bad.sum().item())
        row_failures += int((delta.square().sum(-1).sqrt() >
            0.01*y.square().sum(-1).sqrt()+floor*math.sqrt(512)).sum().item())
        zero_nonzero += int(((y == 0) & (x != 0)).sum().item())
        if len(outliers) < 32:
            for row, col in bad.nonzero()[:32-len(outliers)].tolist():
                outliers.append(dict(flat_row=start+row, column=col, observed=float(x[row,col].item()),
                    reference=float(y[row,col].item()), limit=float(limit[row,col].item())))
    relative = math.sqrt(error2) / max(math.sqrt(norm2), torch.finfo(torch.float32).tiny)
    return dict(finite=finite, relative_L2=relative, maximum_absolute_error=maximum,
        coordinate_failures=coordinate_failures, row_failures=row_failures,
        zero_reference_coordinate_nonzero=zero_nonzero, first32_outliers=outliers,
        diagnostic_screen_pass=finite and relative <= 0.005 and not coordinate_failures and not row_failures,
        FP32_oracle_error_certified=False, numerical_qualified=False)


def run(torch, q, k, v, incoming, *, fixture_receipt, enabled=False, counter_evidence=None):
    if not enabled:
        raise RuntimeError("Root must admit bounded operation before passing CUDA tensors")
    # The existing root queue/admission verifies live owners, source closure and
    # fixture bytes BEFORE this function. This helper does not issue authority.
    impl = candidate()
    fixture_gate(fixture_receipt, q.shape[2])
    native = impl.native().create(torch, enabled=True)
    fused = impl.create(torch, enabled=True)
    native.validate(q, k, v, incoming, window=None)
    if native.flags() != [True, False, False, False, False]:
        raise ValueError("Original strict deterministic/precision region required")
    if sum(x.numel()*x.element_size() for x in (q,k,v,incoming)) > LIMITS["fixture_CUDA_bytes_max"]:
        raise ValueError("Represented fixture memory budget")
    deadline = time.monotonic() + LIMITS["worker_timeout_seconds"]
    torch.cuda.reset_peak_memory_stats(q.device)
    phase_times = {}

    def timed(name, function):
        if time.monotonic() >= deadline:
            raise TimeoutError("Bounded operation deadline")
        torch.cuda.synchronize(q.device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        start = time.perf_counter()
        result = function()
        end.record()
        torch.cuda.synchronize(q.device)
        row = dict(host_seconds=time.perf_counter()-start, CUDA_event_seconds=begin.elapsed_time(end)/1000)
        phase_times.setdefault(name, []).append(row)
        if torch.cuda.max_memory_reserved(q.device) > LIMITS["GPU_peak_reserved_bytes"]:
            raise MemoryError("Declared operation reserved-memory cap")
        return result

    ny = timed("native_numerical_FW", lambda: native.forward(q,k,v,None))
    ng = timed("native_numerical_VJP", lambda: native.vjp(q,k,v,incoming,None))
    cy = timed("candidate_numerical_FW", lambda: fused.forward(q,k,v,None))
    cg = timed("candidate_JIT_and_numerical_VJP", lambda: fused.vjp(q,k,v,incoming,None))
    ideal = timed("FP32_reference_FW_and_VJP", lambda: reference().reference(torch,q,k,v,incoming,None,1.0))
    comparisons = {}
    for index, name in enumerate(("Y", "gQ", "gK", "gV")):
        actual_native = ny if index == 0 else ng[index-1]
        actual_candidate = cy if index == 0 else cg[index-1]
        comparisons[name] = dict(native_to_FP32=errors(torch,actual_native,ideal[name]),
            candidate_to_FP32=errors(torch,actual_candidate,ideal[name]),
            native_candidate_exact=bool(torch.equal(actual_native,actual_candidate)))
    screen = all(row[part]["diagnostic_screen_pass"] for row in comparisons.values()
        for part in ("native_to_FP32", "candidate_to_FP32"))
    unchanged = comparisons["Y"]["native_candidate_exact"] and comparisons["gQ"]["native_candidate_exact"]
    del ny, ng, cy, cg, ideal
    status = "diagnostic_failed"
    speedup = None
    if screen and unchanged:
        status = "diagnostic_pass_timing_pending"
        for repeat in range(LIMITS["timed_repeats"]):
            for label, operation in (("native",native),("candidate",fused)):
                result = timed(label+"_timed_FW", lambda: operation.forward(q,k,v,None))
                del result
                result = timed(label+"_timed_VJP", lambda: operation.vjp(q,k,v,incoming,None))
                del result
            n = phase_times["native_timed_VJP"][-1]["host_seconds"]
            c = phase_times["candidate_timed_VJP"][-1]["host_seconds"]
            if c > 1.25*n:
                status = "stop_clearly_slower"
                break
            status = "provisional_operation_screen_pass"
        speedup = statistics.median(x["host_seconds"] for x in phase_times["native_timed_VJP"]) / statistics.median(
            x["host_seconds"] for x in phase_times["candidate_timed_VJP"])
    return dict(schema="baseline32k_large_fused_KV_operation_result_v1", status=status,
        fixture_receipt=fixture_receipt, policy=POLICY, limits=LIMITS, comparisons=comparisons,
        unchanged_FW_dQ_exact=unchanged, phase_times=phase_times, VJP_speedup_provisional=speedup,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(q.device), native_ledger=dict(native.ledger),
        candidate_ledger=dict(fused.ledger), kv_fusion_ledger=dict(fused.kv_fusion_ledger),
        actual_instruction_or_counter_evidence=counter_evidence, tensor_core_instruction_use_verified=False,
        numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
        training_speedup=None, useful_MFU=None,
        scope="Matched single global attention FW/VJP only. JIT separated. No 600s, whole-job, model-quality or attention-fraction claim.")


if __name__ == "__main__":
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"root_admission_and_real_fixture_required":true}')
