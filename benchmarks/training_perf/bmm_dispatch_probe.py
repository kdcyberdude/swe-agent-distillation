"""Profile native, prefix and halo BMM dispatch on a real captured attention case."""
import argparse
import json
import os
from pathlib import Path
import threading

import pynvml as nvml
import torch
from contraction_probe import band, digest, error, real_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    uuid = "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Dispatch profiling is authorized only on physical GPU2")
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
    try:
        case = real_case(args.cases)
        tokens = case["tokens"]
        width = 640 + tokens % 64
        compacts = {operation: band(*case[operation], width, 64, "compact", 64) for operation in ["AV", "dQ"]}
        variants, outputs = [], {}
        for operation in ["AV", "dQ"]:
            matrix, operand = case[operation]
            compact, compact_operand = compacts[operation]
            for variant, left, right in [("dense", matrix, operand), ("full_K_prefix512", matrix[:, :512], operand), ("halo64", compact, compact_operand)]:
                variants.append({"operation": operation, "variant": variant, "left": left, "right": right})
                warm = torch.matmul(left, right)
                del warm
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as profile:
            for variant in variants:
                label = f"BMM/{variant['operation']}/{variant['variant']}"
                with torch.profiler.record_function(label):
                    outputs[label] = torch.matmul(variant["left"], variant["right"])
                    torch.cuda.synchronize()
        trace_path = args.output / "bmm-dispatch.trace.json"
        profile.export_chrome_trace(str(trace_path))
        events = json.loads(trace_path.read_text())["traceEvents"]
        labels = [e for e in events if e.get("cat") == "user_annotation" and e["name"].startswith("BMM/")]
        cpu = {e["args"]["External id"]: e for e in events if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
        results = []
        for variant in variants:
            label = f"BMM/{variant['operation']}/{variant['variant']}"
            annotation = next(e for e in labels if e["name"] == label)
            kernels = []
            for event in events:
                if event.get("cat") != "kernel":
                    continue
                operator = cpu.get(event.get("args", {}).get("External id"))
                if operator and annotation["ts"] <= operator["ts"] < annotation["ts"] + annotation["dur"]:
                    kernels.append({"name": event["name"], "operator": operator["name"],
                        "input_dims": operator.get("args", {}).get("Input Dims"),
                        "grid": event["args"].get("grid"), "block": event["args"].get("block"), "duration_seconds": event["dur"] / 1e6})
            expected = outputs[f"BMM/{variant['operation']}/dense"]
            actual = outputs[label]
            if variant["variant"] == "full_K_prefix512":
                expected = expected[:, :512]
            elif variant["variant"] == "halo64":
                actual = actual.reshape(8, -1, 256)[:, :tokens]
            results.append({"label": label, "left_shape": list(variant["left"].shape), "right_shape": list(variant["right"].shape),
                "left_stride": list(variant["left"].stride()), "right_stride": list(variant["right"].stride()),
                "raw_comparison": error(expected, actual), "kernels": kernels})
        report = {"scope": "Single profiled real contraction per variant; records CUDA kernel names, actual operand strides/shapes and bytes. Diagnostic dispatch evidence, not an isolated speed comparison",
            "execution_gpu": 2, "torch": torch.__version__, "torch_git_version": torch.version.git_version,
            "cuda": torch.version.cuda, "tokens": tokens, "source_case": {k:v for k,v in case.items() if k not in ["AV", "dQ"]},
            "gpu_memory_cap_bytes": 12 * 2**30, "peak_nvml_gpu_used_bytes": peak[0], "variants": results,
            "source": [digest(Path(__file__)), digest(Path(__file__).with_name("contraction_probe.py")), digest(trace_path)]}
        with (args.output / "bmm-dispatch-probe.json").open("x") as file:
            file.write(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"tokens": tokens, "peak_gib": peak[0] / 2**30, "dispatch": [{"label": row["label"], "unequal": row["raw_comparison"]["unequal_bf16_elements"],
            "kernels": [k["name"] for k in row["kernels"] if k["operator"] == "aten::bmm"]} for row in results]}, indent=2), flush=True)
    finally:
        stop.set()
        thread.join()
        nvml.nvmlShutdown()


if __name__ == "__main__":
    main()
