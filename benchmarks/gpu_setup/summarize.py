"""Summarize calibrated hardware rates; compare only identical benchmark sources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
PCIE_GEN4_X16_BYTES_S = 16e9 * 16 * (128 / 130) / 8


def summarize(directory):
    run = json.loads((directory / "run.json").read_text())
    values = {}
    for path in sorted(directory.glob("compute_gpu*.json")):
        if path.name.endswith(".receipt.json"):
            continue
        result = json.loads(path.read_text())
        gpu = int(path.name.split("_")[1].removeprefix("gpu"))
        for row in result["rows"]:
            suffix = "_".join(map(str, row.get("shape_mkn", [])))
            key = f"gpu{gpu}/{row['phase']}" + (f"/{suffix}" if suffix else "")
            info = values.setdefault(key, {"rates": [], "clock_adjusted_utilization_pct": [],
                                           "logical_memory_utilization_pct": [], "name": result["name"]})
            info["rates"].append(row["event_rate"])
            if "clock_adjusted_compute_utilization_pct" in row:
                info["clock_adjusted_utilization_pct"].append(row["clock_adjusted_compute_utilization_pct"])
            if "logical_memory_bandwidth_utilization_pct" in row:
                info["logical_memory_utilization_pct"].append(row["logical_memory_bandwidth_utilization_pct"])
    for path in sorted(directory.glob("compute_concurrent_r*.json")):
        if path.name.endswith(".receipt.json"):
            continue
        result = json.loads(path.read_text())
        for index, row in enumerate(result["aggregate"]):
            suffix = "_".join(map(str, row.get("shape_mkn") or []))
            key = "six_gpu/" + row["phase"] + (f"/{suffix}" if suffix else "")
            info = values.setdefault(key, {"rates": [], "clock_adjusted_utilization_pct": [],
                                           "logical_memory_utilization_pct": [], "name": "all six, common interval"})
            info["rates"].append(row["median_rate"])
            if row["phase"] == "bf16_gemm":
                peak = sum(rank["rows"][index]["clock_adjusted_dense_bf16_fp32_peak_flops"]
                           for rank in result["per_rank"])
                info["clock_adjusted_utilization_pct"].append(100 * row["median_rate"] / peak)
            if row["phase"] == "vram_copy":
                peak = sum(rank["rows"][index]["nominal_memory_bandwidth_bytes_s"]
                           for rank in result["per_rank"])
                info["logical_memory_utilization_pct"].append(100 * row["median_rate"] / peak)
    for info in values.values():
        info["median_rate"] = statistics.median(info["rates"])
        info["min_rate"], info["max_rate"] = min(info["rates"]), max(info["rates"])
        for key in ("clock_adjusted_utilization_pct", "logical_memory_utilization_pct"):
            if info[key]:
                info["median_" + key] = statistics.median(info[key])
    for key, info in values.items():
        if "/bf16_gemm/" in key:
            nominal = 1124.1 if key.startswith("six_gpu/") else 209.5 if "5090" in info["name"] else 165.2
            info["median_compute_pct_of_nominal_dense_bf16"] = 100 * info["median_rate"] / (nominal * 1e12)
        if key.startswith("six_gpu/"):
            suffix = key.removeprefix("six_gpu/")
            isolated = sum(values[f"gpu{gpu}/{suffix}"]["median_rate"] for gpu in range(6))
            info["sum_isolated_reference_rate"] = isolated
            info["concurrent_efficiency_vs_sum_isolated_pct"] = 100 * info["median_rate"] / isolated
    result = {"run": str(directory), "source_sha256": run["source_sha256"],
              "failures": run.get("failures"), "waived_peer_correctness": run.get("waived_peer_correctness"),
              "nominal_dense_bf16_fp32_tflops": {"5090": 209.5, "4090": 165.2, "six_gpu": 1124.1},
              "nominal_vram_bandwidth_gb_s": {"5090": 1792, "4090": 1008, "six_gpu": 8400},
              "pcie_gen4_x16_encoding_ceiling_gb_s": PCIE_GEN4_X16_BYTES_S / 1e9,
              "assumptions": ["Dense BF16, FP32 accumulation; one FMA counts as two FLOPs; no sparsity",
                              "Official compute ratings use published boost clocks; measured boost clocks can exceed those ratings",
                              "Clock-adjusted compute envelope = 512 FLOP/SM/cycle times measured SM count and sampled active clock",
                              "VRAM copy bandwidth counts logical reads plus writes of 512 MiB buffers, exceeding L2",
                              "VRAM utilization is a traffic-based estimate, not measured DRAM-counter utilization",
                              "Six-GPU aggregate uses summed work over worst-rank synchronized batch wall time",
                              "Per-GPU VRAM bandwidths are independent pools, not one shared memory interface",
                              "An empirical GEMM/copy reference is workload-specific, not a universal hardware maximum",
                              "Instantaneous NVML clocks do not integrate kernel clocks; estimated compute percentages may slightly exceed 100%; do not interpret them as counter-measured occupancy"],
              "specification_source": "https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf",
              "metrics": values}
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# GPU hardware baseline", "", "Rates are decimal TFLOP/s or GB/s. Percentages use the stated hardware envelope.", "",
             "| GPU/workload | Rate | Nominal BF16 peak | Clock-adjusted compute estimate | Logical VRAM bandwidth utilization |", "|---|---:|---:|---:|---:|"]
    for key, info in values.items():
        unit = 1e12 if "gemm" in key else 1e9
        compute = info.get("median_clock_adjusted_utilization_pct")
        memory = info.get("median_logical_memory_utilization_pct")
        nominal = info.get("median_compute_pct_of_nominal_dense_bf16")
        percentages = " | ".join("—" if value is None else f"{value:.1f}%" for value in (nominal, compute, memory))
        lines.append(f"| {key} | {info['median_rate']/unit:.2f} | {percentages} |")
    lines += ["", "| Six-GPU workload | Concurrent rate / sum of measured isolated rates |", "|---|---:|"]
    for key, info in values.items():
        if key.startswith("six_gpu/"):
            lines.append(f"| {key} | {info['concurrent_efficiency_vs_sum_isolated_pct']:.1f}% |")
    lines += ["", "These calibrations do not establish full training MFU or a patched-driver improvement.", "",
              *[f"- {item}" for item in result["assumptions"]], "",
              f"[NVIDIA specification]({result['specification_source']})", ""]
    (directory / "summary.md").write_text("\n".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    after = summarize(args.run.resolve())
    if args.before:
        before = summarize(args.before.resolve())
        if before["source_sha256"] != after["source_sha256"]:
            raise ValueError("Before/after benchmark sources differ; rerun matching sources")
        compared = {key: {"before": before["metrics"][key]["median_rate"],
                          "after": value["median_rate"],
                          "rate_change_pct": 100 * (value["median_rate"] / before["metrics"][key]["median_rate"] - 1)}
                    for key, value in after["metrics"].items() if key in before["metrics"]}
        (args.run / "comparison.json").write_text(json.dumps(compared, indent=2) + "\n")
    print(f"Wrote {args.run / 'summary.md'}")


if __name__ == "__main__":
    main()
