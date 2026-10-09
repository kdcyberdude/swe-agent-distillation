"""Default-off exact-integer FP32 operand/reduction screen; no tensors or promotion."""
import argparse
from decimal import Decimal, localcontext
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-reference-accuracy-resume-20261010-"
ENTRY = Path(__file__).resolve()
RESULT = HERE / (PREFIX + "stable-delta-operand-screen-result-v1.json")
RECEIPT = HERE / (PREFIX + "stable-delta-operand-screen-receipt-v1.json")
COST = {"CPU": 44, "math_threads": 1, "AS_bytes": 256 * 2**20, "seconds": 15,
        "small_source_JSON_bytes_ceiling": 8 * 2**20, "tensor_payload_bytes": 0,
        "framework_GPU_calls": 0, "new_FP64_contractions": 0}
CLOSED = {"path": str(HERE / (PREFIX + "internal-delta-closed-readout-v2.json")),
          "bytes": 9595, "sha256": "5e381d4eb4e4c9513a1e8a4fde298131446967c9966aaa89fb4187fc7c29ee02"}
SELECTED = {"path": str(HERE / (PREFIX + "selected-row-worker-v1.py")), "bytes": 20327,
            "sha256": "561dafb22960dd3ad6c9ef54381a9f75db9c8c45795c92b9f43e5cb97d8ed392"}
HIGHER = {"path": str(HERE / (PREFIX + "selected-row-result-v1.json")), "bytes": 269810,
          "sha256": "0f3d000f77564800d0054e6cbcb6e9d8bc81251f25bdc8f7df2c61bc9da1b7b4"}
QUALIFICATION = {k: False for k in ("numerical", "pilot", "performance", "broader_quality", "hardware_limit")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def units(bits):
    exponent, fraction = (bits >> 23) & 255, bits & 0x7fffff
    require(exponent != 255, "Nonfinite FP32 rejected")
    magnitude = fraction if exponent == 0 else (0x800000 + fraction) << (exponent - 1)
    return -magnitude if bits >> 31 else magnitude


def rshift_even(value, shift):
    if shift <= 0:
        return value << -shift
    quotient, remainder = divmod(value, 1 << shift)
    halfway = 1 << (shift - 1)
    return quotient + int(remainder > halfway or (remainder == halfway and quotient & 1))


def rounded(integer, power, negative_zero=False):
    """Round exact integer * 2**power to finite IEEE binary32, nearest/ties-even."""
    sign = integer < 0 or (integer == 0 and negative_zero)
    value = abs(integer)
    if value == 0:
        return int(sign) << 31
    exponent = value.bit_length() - 1 + power
    if exponent < -126:
        mantissa = rshift_even(value, -149 - power)
        require(mantissa <= 0x800000, "Subnormal rounding boundary")
        return (int(sign) << 31) | mantissa
    mantissa = rshift_even(value, exponent - 23 - power)
    if mantissa == 0x1000000:
        exponent += 1
        mantissa >>= 1
    require(exponent <= 127, "FP32 overflow rejected")
    require(0x800000 <= mantissa < 0x1000000, "Normal FP32 mantissa")
    return (int(sign) << 31) | ((exponent + 127) << 23) | (mantissa - 0x800000)


def add(a, b):
    return rounded(units(a) + units(b), -149,
                   negative_zero=(a == b == 0x80000000))


def subtract(a, b):
    return add(a, b ^ 0x80000000)


def multiply(a, b):
    return rounded(units(a) * units(b), -298,
                   negative_zero=bool((a ^ b) >> 31))


def represented_bits(text):
    value = Decimal(text)
    require(value.is_finite(), "Finite retained scalar")
    numerator, denominator = value.as_integer_ratio()
    integral, remainder = divmod(abs(numerator) << 149, denominator)
    require(remainder == 0, "Exact retained FP32 dyadic scalar")
    bits = rounded(-integral if numerator < 0 else integral, -149, value.is_signed())
    require(units(bits) == (-integral if numerator < 0 else integral), "Scalar exactly represented in FP32")
    return bits


def sequential(values):
    total = 0
    for value in values:
        total = add(total, value)
    return total


def pairwise(values):
    values = list(values)
    require(len(values) == 512, "Fixed 512 product tree")
    while len(values) > 1:
        values = [add(values[i], values[i + 1]) for i in range(0, len(values), 2)]
    return values[0]


def compensated(values):
    total = correction = 0
    for value in values:
        following = add(total, value)
        if abs(units(total)) >= abs(units(value)):
            error = add(subtract(total, following), value)
        else:
            error = add(subtract(value, following), total)
        correction = add(correction, error)
        total = following
    return add(total, correction)


def analytic():
    checks = []
    for name, actual, expected in (
        ("half_ULP_even_lower", add(0x3f800000, 0x33800000), 0x3f800000),
        ("half_ULP_even_upper", add(0x3f800001, 0x33800000), 0x3f800002),
        ("subnormal_normal_boundary", add(0x007fffff, 1), 0x00800000),
        ("normal_to_subnormal_product", multiply(0x00800000, 0x3f000000), 0x00400000),
        ("subnormal_half_tie_zero", multiply(1, 0x3f000000), 0),
        ("subnormal_half_tie_even", multiply(3, 0x3f000000), 2),
        ("negative_zero_product", multiply(0x80000000, 0x3f800000), 0x80000000),
        ("both_negative_zero_add", add(0x80000000, 0x80000000), 0x80000000),
        ("exact_cancellation_positive_zero", add(0x3f800000, 0xbf800000), 0),
        ("independent_analytic_seven_quarters", add(multiply(0x3f800000, 0x3e800000),
           multiply(0x40000000, 0x3f400000)), 0x3fe00000)):
        require(actual == expected, "RNE analytic " + name)
        checks.append(name)
    for name, operation in (("overflow_finite_guard", lambda: multiply(0x7f7fffff, 0x40000000)),
                            ("nonfinite_input_guard", lambda: units(0x7f800000)),
                            ("nonrepresented_scalar_guard", lambda: represented_bits("0.1"))):
        try:
            operation()
        except ValueError:
            checks.append(name)
        else:
            raise ValueError("Missing " + name)
    return checks


def run():
    started = time.monotonic()
    started_UTC = datetime.now(timezone.utc).isoformat()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Operand screen15s")))
    signal.alarm(15)
    resource.setrlimit(resource.RLIMIT_AS, (COST["AS_bytes"], COST["AS_bytes"]))
    require(os.sched_getaffinity(0) == {44} and all(os.environ.get(k) == "1" for k in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")), "CPU44/math1")
    require(not RESULT.exists() and not RECEIPT.exists(), "Immutable fresh screen outputs")
    ledger = {}
    def pinned(ref):
        path = Path(ref["path"])
        require(path.stat().st_size <= 4 * 2**20, "Small named source/JSON only")
        data = path.read_bytes()
        ledger[str(path)] = len(data)
        require(sum(ledger.values()) <= COST["small_source_JSON_bytes_ceiling"]
                and len(data) == ref["bytes"] and hashlib.sha256(data).hexdigest() == ref["sha256"], "Fresh small source pin/budget")
        return data
    closure = json.loads(pinned(CLOSED))
    require(closure["closure_passed"] and all(closure["gates"].values()), "Actual D source/lease/capture closure")
    actual = json.loads(pinned(closure["result"]))
    higher = json.loads(pinned(HIGHER))
    require(actual["full_native_calls"] == 4 and actual["flags_restored"] and actual["owned_allocator_cleanup_pass"]
            and not any(actual["qualification"].values()) and not any(higher["qualification"].values()), "Held completed actual diagnostic")
    source = pinned(SELECTED)
    spec = importlib.util.spec_from_file_location("frozen_dyadic_only", SELECTED["path"])
    selected = importlib.util.module_from_spec(spec)
    exec(compile(source, SELECTED["path"], "exec"), selected.__dict__)
    checks, rows = analytic(), []
    for row_id in ([0, 1, 989], [0, 21, 1298]):
        cases = [c for c in actual["cases"] if c["row_id"] == row_id]
        require(len(cases) == 2 and all(c["exact_captured_gQ_repeat"] for c in cases), "Both captured-native repeats")
        a, b = cases
        require(a["FP32_internal_out_decimal"] == b["FP32_internal_out_decimal"]
                and a["FP32_incoming_decimal"] == b["FP32_incoming_decimal"], "Same retained operand repeats")
        left, right = [list(map(represented_bits, a[k])) for k in
                       ("FP32_internal_out_decimal", "FP32_incoming_decimal")]
        require(len(left) == len(right) == 512, "Exactly two512-value FP32 operands")
        for values, digest in ((left, a["FP32_internal_out_sha256"]), (right, a["FP32_incoming_sha256"])):
            require(hashlib.sha256(b"".join(struct.pack("<I", v) for v in values)).hexdigest() == digest,
                    "Exact represented FP32 operand byte digest")
        exact_integer = sum(units(x) * units(y) for x, y in zip(left, right))
        exact = selected.dyadic(exact_integer, -298)
        require(exact == Decimal(a["exact_internal_FP32_operand_dot"]), "Original exact operand dot reused")
        hp = next(r for r in higher["rows"] if r["row_id"] == row_id)
        true_u = Decimal(hp["precisions"][1]["diagnostics"]["u"])
        require(true_u == Decimal(a["existing_Decimal120_u"]), "Same represented-input Decimal120u")
        products = [multiply(x, y) for x, y in zip(left, right)]
        exact_rounded_products = selected.dyadic(sum(units(v) for v in products), -149)
        replay = Decimal(a["FP32_delta_source_expression"])
        variants = {}
        with localcontext() as context:
            context.prec = 120
            for name, function in (("sequential", sequential), ("pairwise", pairwise), ("FP32_Neumaier", compensated)):
                bits = function(products)
                require(bits == function(products), "Deterministic emulated fixed order")
                value = selected.dyadic(units(bits), -149)
                error = value - true_u
                variants[name] = {"bits_hex": f"{bits:08x}", "value": str(value),
                    "minus_exact_operand_dot": str(value - exact),
                    "sum_rounding_error_on_F32_products": str(value - exact_rounded_products),
                    "minus_Decimal120u": str(error),
                    "abs_u_error_divided_by_observed_replay_error": str(abs(error / (replay - true_u))),
                    "u_error_smaller_than_observed_replay": abs(error) < abs(replay - true_u)}
            rows.append({"row_id": row_id, "operand_digests_verified": True,
                "FP32_out_sha256": a["FP32_internal_out_sha256"], "FP32_incoming_sha256": a["FP32_incoming_sha256"],
                "true_Decimal120u": str(true_u), "exact_represented_FP32_operand_dot": str(exact),
                "exact_sum_of_FP32_rounded_products": str(exact_rounded_products),
                "F32_product_rounding_error": str(exact_rounded_products - exact),
                "internal_out_operand_dot_error_vs_trueu": str(exact - true_u),
                "observed_native_expression_replay": str(replay),
                "observed_replay_minus_exact_operand_dot": str(replay - exact),
                "observed_replay_minus_Decimal120u": str(replay - true_u), "emulated_variants": variants,
                "native_gQ_relative_l2_vs_Decimal120": a["native_vs_higher_diagnostic"]["relative_l2"],
                "existing_0_01_gQ_failure_unchanged": True,
                "reference_80_vs_120_diagnostic": hp["precision_80_vs_120"]})
    require(not any(m in sys.modules for m in ("torch", "numpy", "transformers", "safetensors", "triton")), "No framework import")
    all_compensated = all(r["emulated_variants"]["FP32_Neumaier"]["u_error_smaller_than_observed_replay"] for r in rows)
    report = {"schema": "exact_integer_FP32_operand_reduction_screen_v1", "status": "COMPLETED_CPU_SCALAR_SCREEN_ALL_QUALIFICATION_HELD",
        "cost_declared_before_execution": COST, "analytic_checks": checks, "rows": rows,
        "CPU_emulation_scope": "IEEE binary32 RN-even, gradual underflow; every product/add rounded separately. Fixed CPU trees, not actual GPU native reduction, FMA, grid or layout.",
        "decision": "No compensated-only GPU replacement justified: it does not reduce both retained true-u scalar errors." if not all_compensated else
                    "Both scalar errors improve, but gQ causality and accuracy untested; operation-only centered-VJP ablation still required.",
        "qualification": QUALIFICATION, "gQ_coordinate_predicate": "UNKNOWN original whole-component FP32 RMS; not substituted",
        "current_qualified_best_unchanged": True, "payload_bytes_read": 0,
        "source_pins": [CLOSED, closure["result"], HIGHER, SELECTED]}
    data = (json.dumps(report, indent=2) + "\n").encode()
    require(len(data) <= 2**20, "Bounded scalar report")
    RESULT.write_bytes(data)
    source_data = ENTRY.read_bytes()
    ledger[str(ENTRY)] = len(source_data)
    elapsed = time.monotonic() - started
    receipt = {"schema": "bounded_direct_CPU_operand_screen_receipt_v1", "exit_code": 0, "CPU": 44,
        "math_threads": 1, "AS_bytes": COST["AS_bytes"], "wall_cap_seconds": 15, "elapsed_seconds": elapsed, "started_UTC": started_UTC,
        "finished_UTC": datetime.now(timezone.utc).isoformat(),
        "source": {"path": str(ENTRY), "bytes": len(source_data), "sha256": hashlib.sha256(source_data).hexdigest()},
        "output": {"path": str(RESULT), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()},
        "command_argv": list(sys.argv), "actual_affinity": sorted(os.sched_getaffinity(0)),
        "unique_small_source_JSON_bytes": sum(ledger.values()), "read_ledger": ledger,
        "tensor_payload_bytes": 0, "framework_GPU_calls": 0, "new_FP64_contractions": 0,
        "peak_RSS_bytes": int(next(line for line in Path("/proc/self/status").read_text().splitlines()
                                  if line.startswith("VmHWM:")).split()[1]) * 1024,
        "inherited_rusage_maxrss_diagnostic": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "qualified_best_unchanged": True}
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    signal.alarm(0)
    print(json.dumps({"status": report["status"], "result": str(RESULT), "receipt": str(RECEIPT),
                      "seconds": elapsed, "decision": report["decision"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        run()
    else:
        print(json.dumps({"default_off": True, "cost": COST, "no_framework_GPU_payload": True}))
