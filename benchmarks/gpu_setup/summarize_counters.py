"""Summarize the separate, privileged hardware probes from Nsight Compute CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


DEVICES = {"GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4": ("GPU 0 / RTX 5090", 1792),
           "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445": ("GPU 2 / RTX 4090", 1008)}


def number(row, key):
    return float(row[key].replace(",", ""))


def summarize(directory):
    probes = []
    for uuid, (name, nominal_gb_s) in DEVICES.items():
        path = directory / (uuid + ".csv")
        lines = path.read_text().splitlines()
        if any("==ERROR==" in line for line in lines):
            raise ValueError("Profiler error in " + str(path))
        header = next(i for i, line in enumerate(lines) if line.startswith('"ID","Process ID"'))
        records = [row for row in csv.DictReader(lines[header:]) if row["ID"]]
        if len(records) != 2:
            raise ValueError("Exactly one GEMM and one bandwidth probe required")
        for row in records:
            kernel = row["Kernel Name"]
            if "cutlass" in kernel:
                phase = "bf16_gemm_8192"
            elif "vectorized_elementwise_kernel" in kernel:
                phase = "vram_add_zero_512mib"
            else:
                raise ValueError("Unexpected profiled kernel: " + kernel)
            seconds = number(row, "gpu__time_duration.sum") / 1e9
            dram_gb_s = number(row, "dram__bytes.sum.per_second") / 1e9
            probes.append({"gpu": name, "uuid": uuid, "phase": phase, "kernel": kernel,
                           "duration_seconds": seconds,
                           "gemm_tflops": 2 * 8192 ** 3 / seconds / 1e12 if phase == "bf16_gemm_8192" else None,
                           "tensor_pipeline_active_pct": number(row, "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
                           "dram_utilization_pct_of_sustained_peak": number(row, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
                           "counter_dram_gb_s": dram_gb_s,
                           "counter_dram_pct_of_nominal_specification": 100 * dram_gb_s / nominal_gb_s,
                           "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        if {row["phase"] for row in probes if row["uuid"] == uuid} != {"bf16_gemm_8192", "vram_add_zero_512mib"}:
            raise ValueError("Missing hardware probe")
    return {"scope": "Isolated warmed hardware probes on GPUs 0 and 2; separate from unprofiled training",
            "capture": str(directory), "probes": probes,
            "notes": ["Tensor pipeline active cycles are not FLOPS utilization or occupancy",
                      "Counter DRAM bytes include actual device traffic; the probe buffers exceed L2",
                      "Nsight replay changes execution; use unprofiled repeated GEMMs for the throughput reference",
                      "Clocks and caches were left uncontrolled to match normal operation",
                      "These probes do not measure training DRAM utilization or concurrent six-GPU counter utilization"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    directory = args.capture.resolve()
    result = summarize(directory)
    prefix = directory.parent / (directory.name + "-summary")
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Hardware counter baseline", "", result["scope"], "",
             "| GPU | Probe | Tensor pipeline active | DRAM sustained peak | Counter DRAM GB/s | Profiled GEMM TFLOP/s |",
             "|---|---|---:|---:|---:|---:|"]
    for row in result["probes"]:
        flops = f"{row['gemm_tflops']:.2f}" if row["gemm_tflops"] is not None else "—"
        lines.append(f"| {row['gpu']} | {row['phase']} | {row['tensor_pipeline_active_pct']:.2f}% | "
                     f"{row['dram_utilization_pct_of_sustained_peak']:.2f}% | {row['counter_dram_gb_s']:.2f} | {flops} |")
    lines += ["", *[f"- {note}" for note in result["notes"]], ""]
    prefix.with_suffix(".md").write_text("\n".join(lines))
    print(f"Wrote {prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()
