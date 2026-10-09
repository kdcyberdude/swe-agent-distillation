"""Bounded progressive attention attribution on an actual captured update."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import threading

import pynvml as nvml
import torch
from safetensors.torch import load_file


def digest(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def raw_error(reference, candidate):
    a, b = reference.contiguous(), candidate.contiguous()
    mismatch = a.view(torch.int16) != b.view(torch.int16)
    locations = mismatch.nonzero()[:12].tolist()
    return {"raw_bytes_exact": not bool(mismatch.any()), "unequal_bf16_elements": int(mismatch.sum()),
        "elements": a.numel(), "mismatch_examples": [{"index": index,
            "reference_bits": int(a.view(torch.int16)[tuple(index)]) & 65535,
            "candidate_bits": int(b.view(torch.int16)[tuple(index)]) & 65535,
            "reference": float(a[tuple(index)]), "candidate": float(b[tuple(index)])} for index in locations]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=[2, 4], required=True)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    authorized = {2: "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445", 4: "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c"}
    uuid = authorized[args.physical_gpu]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("The launcher must grant exactly the selected physical GPU")
    torch.cuda.set_per_process_memory_fraction(11.25 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    set_threads = torch.set_num_threads
    set_threads(2)
    torch.set_num_threads = lambda _: set_threads(2)
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(uuid)
    stop = threading.Event()
    peak = [0]

    def sample():
        while not stop.is_set():
            used = nvml.nvmlDeviceGetMemoryInfo(handle).used
            peak[0] = max(peak[0], used)
            if used > 12 * 2**30:
                os._exit(86)
            stop.wait(.05)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    probe = Path(__file__).with_name("attention_probe.py")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"scope": "Actual captured continuous-update attention input/output/upstream; progressive component arithmetic and ABBA events, no fulltraining speed or convergence claim",
        "execution_gpu": args.physical_gpu, "execution_uuid": uuid, "gpu_memory_cap_bytes": 12 * 2**30,
        "allocator_limit_gib": 11.25, "source": [digest(probe), digest(Path(__file__))], "stages": []}
    try:
        for stage in ["recompute", "window_score_4090", "window_vjp_4090", "window_dp_4090", "window_av_4090", "window_dq_4090"]:
            output = args.output / stage
            output.mkdir()
            sys.argv = [str(probe), "--cases", str(args.cases), "--output", str(output),
                "--repeats", str(args.repeats), "--implementation", "window_score" if stage == "window_score_4090" else stage]
            runpy.run_path(str(probe), run_name="__main__")
            detail = json.loads((output / "attention-probe.json").read_text())
            for case in detail["results"]:
                kind = case["kind"]
                reference = load_file(str(output / f"{kind}-reference.safetensors"))
                candidate = load_file(str(output / f"{kind}-candidate.safetensors"))
                case["raw_comparisons"] = {name: raw_error(reference[name], candidate[name]) for name in reference}
            report["stages"].append({"implementation": stage, "results": detail["results"],
                "evidence": [digest(output / "attention-probe.json")]})
            report["peak_nvml_gpu_used_bytes"] = peak[0]
            (args.output / "progressive-attention-probe.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({"stage": stage, "raw_exact": {case["kind"]:
                {name: check["raw_bytes_exact"] for name, check in case["raw_comparisons"].items()}
                for case in detail["results"]}}), flush=True)
    finally:
        stop.set()
        thread.join()
        nvml.nvmlShutdown()
        torch.set_num_threads = set_threads
    report["peak_nvml_gpu_used_bytes"] = peak[0]
    report["peak_allocator_reserved_bytes"] = torch.cuda.max_memory_reserved()
    (args.output / "progressive-attention-probe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
