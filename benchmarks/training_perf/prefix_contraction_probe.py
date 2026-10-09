"""Test native full-K prefix slices plus compact halo contractions; no training claim."""
import argparse
import json
import os
from pathlib import Path
import statistics
import threading

import pynvml as nvml
import torch
from contraction_probe import band, digest, error, real_case, timed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=[2, 4], required=True)
    parser.add_argument("--prefixes", default="128,256,512,576,640")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    uuids = {2: "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445", 4: "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c"}
    uuid = uuids[args.physical_gpu]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Exactly the leased physical GPU must be selected")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(11.25 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(uuid)
    peak, stop = [0], threading.Event()

    def sample():
        while not stop.is_set():
            used = nvml.nvmlDeviceGetMemoryInfo(handle).used
            peak[0] = max(peak[0], used)
            if used > 12 * 2**30:
                os._exit(86)
            stop.wait(.05)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    report = {"scope": "Actual captured update vectors; native full-K prefix slices with original strides, compact halo64 for remaining rows. Full matrix byte gates and diagnostic ABBA events; no fulltraining speed claim",
        "execution_gpu": args.physical_gpu, "execution_uuid": uuid, "gpu_memory_cap_bytes": 12 * 2**30,
        "allocator_limit_gib": 11.25, "source": [digest(Path(__file__)), digest(Path(__file__).with_name("contraction_probe.py"))],
        "hypothesis": "Native full-K prefix preserves early-row accumulation; reducing M can change GEMM selection and must independently pass byte gates",
        "contractions": []}
    try:
        case = real_case(args.cases)
        report.update({k: v for k, v in case.items() if k not in ["AV", "dQ"]})
        tokens = case["tokens"]
        prefixes = [int(value) for value in args.prefixes.split(",")]
        if any(not 0 < prefix <= tokens for prefix in prefixes):
            raise ValueError("Prefix must fit the captured sequence")
        for operation in ["AV", "dQ"]:
            matrix, operand = case[operation]
            dense = lambda: torch.bmm(matrix, operand)
            _, expected = timed(dense)
            width = 640 + tokens % 64
            packing_ms, (compact, compact_operand) = timed(lambda: band(matrix, operand, width, 64, "compact", 64))
            packed = lambda: torch.matmul(compact, compact_operand).reshape(8, -1, 256)[:, :tokens]
            _, baseline = timed(packed)
            result = {"operation": operation, "tokens": tokens, "halo64_width": width,
                "generic_packing_ms": packing_ms, "halo64_vs_dense": error(expected, baseline),
                "dense_matrix_stride": list(matrix.stride()), "native_operand_stride": list(operand.stride()), "prefixes": []}
            del baseline
            for prefix in prefixes:
                native_prefix = lambda: torch.bmm(matrix[:, :prefix], operand)
                _, actual_prefix = timed(native_prefix)
                prefix_check = error(expected[:, :prefix], actual_prefix)
                del actual_prefix

                def hybrid():
                    output = packed().clone()
                    output[:, :prefix].copy_(native_prefix())
                    return output

                _, actual = timed(hybrid)
                full_check = error(expected, actual)
                del actual
                rows = []
                for _ in range(args.repeats):
                    for name, function in [("dense", dense), ("hybrid", hybrid), ("hybrid", hybrid), ("dense", dense)]:
                        milliseconds, output = timed(function)
                        rows.append({"implementation": name, "milliseconds": milliseconds})
                        del output
                medians = {name: statistics.median(r["milliseconds"] for r in rows if r["implementation"] == name) for name in ["dense", "hybrid"]}
                result["prefixes"].append({"prefix_rows": prefix, "native_prefix_vs_full_dense": prefix_check,
                    "hybrid_vs_full_dense": full_check, "rows": rows, "median_ms": medians,
                    "core_speedup": medians["dense"] / medians["hybrid"],
                    "scope": "Hybrid core includes full-K prefix GEMM and clone/splice; excludes generic dense-to-band extraction. Worker fused packing and fullmodel gates remain untested"})
                print(json.dumps({"operation": operation, "prefix": prefix, "prefix_exact": prefix_check["raw_bytes_exact"],
                    "full_unequal": full_check["unequal_bf16_elements"], "median_ms": medians}), flush=True)
            report["contractions"].append(result)
            del matrix, operand, expected, compact, compact_operand
            report["peak_nvml_gpu_used_bytes"] = peak[0]
            (args.output / "prefix-contraction-probe.json").write_text(json.dumps(report, indent=2) + "\n")
        del case
        torch.cuda.empty_cache()
    finally:
        stop.set()
        thread.join()
        nvml.nvmlShutdown()
    report["peak_nvml_gpu_used_bytes"] = peak[0]
    report["peak_allocator_reserved_bytes"] = torch.cuda.max_memory_reserved()
    (args.output / "prefix-contraction-probe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
