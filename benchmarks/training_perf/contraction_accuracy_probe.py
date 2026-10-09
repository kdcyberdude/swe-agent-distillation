"""Prespecified sampled FP64 accuracy of same-input BF16 AV/dQ contractions."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

import pynvml as nvml
import torch
from safetensors.torch import load_file, save_file
from contraction_probe import band, digest, error, real_case


def percentiles(values):
    values = values.flatten()
    return dict(zip(["p50", "p90", "p99", "p99.9", "p99.99", "max"],
                    torch.quantile(values, torch.tensor([.5, .9, .99, .999, .9999, 1.], dtype=values.dtype)).tolist()))


def ordered_bits(values):
    bits = values.contiguous().view(torch.int16).to(torch.int32) & 65535
    return torch.where(bits < 32768, bits + 32768, 32768 - (bits & 32767))


def rounded_bf16(values):
    # Converting double directly can double-round via float32. Round in FP64
    # to the BF16 grid first; the resulting grid value is exact in float32.
    _, exponent = torch.frexp(values.abs())
    spacing = torch.pow(2., (exponent - 8).clamp_min(-133).double())
    return torch.copysign(torch.round(values.abs() / spacing) * spacing, values).to(torch.bfloat16)


def assess(reference, actual, magnitude, rows):
    rounded = rounded_bf16(reference)
    spacing = torch.pow(2., torch.floor(torch.log2(rounded.double().abs())).clamp_min(-126) - 7)
    rms = float(reference.square().mean().sqrt())
    absolute = (actual.double() - reference).abs()
    row_rms = reference.square().mean(-1).sqrt()
    row_error = absolute.square().mean(-1).sqrt()
    limit = 1.5 * spacing + 1e-6 * rms
    violations = (absolute > limit).nonzero()
    row_violations = (row_error > .0045 * row_rms + 1e-6 * rms).nonzero()
    steps = (ordered_bits(actual) - ordered_bits(rounded)).abs().double()
    nearzero = reference.abs() <= 1e-6 * rms
    condition = magnitude / reference.abs()
    finite_condition = condition[torch.isfinite(condition)]

    def coordinate(index):
        h, r, d = index
        return {"index": [h, rows[r], d], "reference_fp64": float(reference[h, r, d]),
                "actual_bf16": float(actual[h, r, d]), "absolute_error": float(absolute[h, r, d]),
                "error_in_bf16_ulp": float(absolute[h, r, d] / spacing[h, r, d]),
                "steps_from_correct_rounding": int(steps[h, r, d]),
                "sum_absolute_products": float(magnitude[h, r, d]),
                "condition": float(condition[h, r, d]) if torch.isfinite(condition[h, r, d]) else None}

    worst = torch.topk((absolute / limit).flatten(), 16).indices
    indices = [[int(i // (len(rows) * 256)), int(i // 256 % len(rows)), int(i % 256)] for i in worst]
    return {"passes_prespecified_component_budget": bool(torch.isfinite(actual).all()) and not len(violations) and not len(row_violations),
            "elements": reference.numel(), "reference_global_rms_assessed_entries": rms,
            "finite": bool(torch.isfinite(actual).all()), "absolute_error": percentiles(absolute),
            "error_divided_by_global_rms": percentiles(absolute / rms),
            "error_in_bf16_ulp": percentiles(absolute / spacing),
            "steps_from_correct_rounding": percentiles(steps),
            "relative_rmse": float(absolute.square().mean().sqrt() / rms),
            "per_head_row": [{"head": h, "query_row": rows[r], "reference_rms": float(row_rms[h, r]),
                              "rmse": float(row_error[h, r]), "limit": float(.0045 * row_rms[h, r] + 1e-6 * rms)}
                             for h in range(8) for r in range(len(rows))],
            "elementwise_violations": [coordinate(i) for i in violations.tolist()],
            "row_violation_coordinates": [[h, rows[r]] for h, r in row_violations.tolist()],
            "worst_by_budget_ratio": [coordinate(i) for i in indices],
            "nearzero": {"definition": "abs(ref)<=1e-6 assessed global RMS", "count": int(nearzero.sum()),
                         "max_absolute_error": float(absolute[nearzero].max()) if nearzero.any() else 0.,
                         "max_bf16_steps": float(steps[nearzero].max()) if nearzero.any() else 0.},
            "cancellation_condition_nonzero_reference": percentiles(finite_condition),
            "zero_reference_count": int((reference == 0).sum()),
            "exact_zero_with_nonzero_absolute_product_sum": int(((reference == 0) & (magnitude != 0)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--retained", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=[2, 4], required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan["execution_gpu"] != args.physical_gpu:
        raise ValueError("The predeclared plan must cover this physical GPU")
    for path, expected in plan["evidence_sha256"].items():
        if digest(Path(path))["sha256"] != expected:
            raise ValueError(f"Predeclared source changed: {path}")
    uuids = {2: "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445", 4: "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c"}
    uuid = uuids[args.physical_gpu]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Exactly the leased GPU must be selected")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(11.25 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(uuid)
    stop, peak = threading.Event(), [0]
    began = time.perf_counter()

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], nvml.nvmlDeviceGetMemoryInfo(handle).used)
            if peak[0] > 12 * 2**30 or time.perf_counter() - began > 120:
                os._exit(86)
            stop.wait(.05)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    report = {"scope": "57 prespecified rows, all8heads and256dimensions, SAME represented native CUDA reconstructed P16/dS16; no full-attention or training-quality claim",
              "plan": digest(args.plan), "execution_gpu": args.physical_gpu, "execution_uuid": uuid,
              "torch": torch.__version__, "torch_git": torch.version.git_version, "cuda": torch.version.cuda,
              "source": [digest(Path(__file__)), digest(Path(__file__).with_name("contraction_probe.py"))], "operations": {}}
    try:
        case = real_case(args.cases)
        rows = plan["spot_rows"]
        if len(rows) != 57 or case["tokens"] != plan["tokens"]:
            raise ValueError("Prespecified geometry changed")
        report.update({k: v for k, v in case.items() if k not in ["AV", "dQ"]})
        report["coverage"] = {"rows": rows, "row_fraction": len(rows) / case["tokens"], "full_sequence_assessed": False}
        for operation, stage, signal in [("AV", "window_av_4090", "output"), ("dQ", "window_dq_4090", "query")]:
            matrix, operand = case[operation]
            native = torch.bmm(matrix, operand)[:, rows].cpu()
            compact, compact_operand = band(matrix, operand, 640 + case["tokens"] % 64, 64, "compact", 64)
            halo = torch.matmul(compact, compact_operand).reshape(8, -1, 256)[:, :case["tokens"]][:, rows].cpu()
            del compact, compact_operand
            selected = matrix[:, rows].contiguous()
            reference_gpu = torch.bmm(selected.double(), operand.double())
            magnitude = torch.bmm(selected.double().abs(), operand.double().abs()).cpu()
            reference, a, b = reference_gpu.cpu(), selected.cpu(), operand.cpu().contiguous()
            del selected, reference_gpu
            retained_paths = [args.retained / stage / f"local-{label}.safetensors" for label in ["reference", "candidate"]]
            retained = [load_file(str(path)) for path in retained_paths]
            integrated = [(t[signal].transpose(1, 2)[0] if signal == "output" else t[signal][0])[:, rows] for t in retained]
            consistency = {"native_vs_retained": error(integrated[0], native), "halo_vs_retained_candidate": error(integrated[1], halo),
                           "retained_key_regression": error(retained[0]["key"], retained[1]["key"]),
                           "retained_value_regression": error(retained[0]["value"], retained[1]["value"])}
            metrics = {name: assess(reference, value, magnitude, rows) for name, value in [("native", native), ("halo64", halo), ("correctly_rounded_bf16_floor", rounded_bf16(reference))]}
            check_indices = []
            for result in [metrics["native"], metrics["halo64"]]:
                check_indices += [tuple(e["index"]) for e in result["worst_by_budget_ratio"][:4]]
            original_coords = plan["known_mismatch_positions_original_axes"][operation]
            check_indices += [(i[2], i[1], i[3]) if operation == "AV" else (i[1], i[2], i[3]) for i in original_coords[:4]]
            check_indices += [(0, rows[0], 0), (7, rows[-1], 255), (0, 512, 127), (3, rows[len(rows)//2], 17)]
            checks = []
            for h, row, d in dict.fromkeys(check_indices):
                r = rows.index(row)
                accurate = math.fsum(x * y for x, y in zip(a[h, r].double().tolist(), b[h, :, d].double().tolist()))
                checks.append({"index": [h, row, d], "cpu_fsum": accurate, "gpu_fp64": float(reference[h, r, d]),
                               "absolute_difference": abs(accurate - float(reference[h, r, d])),
                               "bf16_rounding_agrees": bool(rounded_bf16(torch.tensor(accurate, dtype=torch.float64)) == rounded_bf16(reference[h, r, d]))})
            saved = args.output / f"{operation}-reference-proof.safetensors"
            save_file({"matrix16_selected": a, "operand16": b, "reference64": reference, "sum_absolute_products64": magnitude,
                       "native16": native, "halo16": halo, "retained_native16": integrated[0].contiguous(),
                       "retained_candidate16": integrated[1].contiguous()}, str(saved))
            hashes = {name: hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                      for name, t in [("matrix16_selected", a), ("operand16", b)]}
            result = {"consistency_diagnostics": consistency, "same_input_reference_applies_to_retained_candidate": consistency["halo_vs_retained_candidate"]["raw_bytes_exact"],
                      "metrics": metrics, "cpu_fsum_checks": checks, "reference_operand_sha256": hashes,
                      "reference_proof": digest(saved), "retained_sources": [digest(p) for p in retained_paths],
                      "original_matrix_stride": list(matrix.stride()), "original_operand_stride": list(operand.stride())}
            report["operations"][operation] = result
            print(json.dumps({"operation": operation, "consistency": {k: v["raw_bytes_exact"] for k, v in consistency.items()},
                              "passes": {k: v["passes_prespecified_component_budget"] for k, v in metrics.items()}, "elapsed_seconds": time.perf_counter()-began}), flush=True)
            del a, b, reference, magnitude, native, halo, integrated, retained
        del case
        torch.cuda.empty_cache()
    finally:
        stop.set()
        thread.join()
        nvml.nvmlShutdown()
    report.update(worker_seconds=time.perf_counter()-began, peak_nvml_used_bytes=peak[0],
                  peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved())
    with (args.output / "contraction-accuracy-probe.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
