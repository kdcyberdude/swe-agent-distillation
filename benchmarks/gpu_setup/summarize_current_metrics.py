"""Summarize observed Nsight device-counter windows, separate from training MFU."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from run import UUIDS

METRICS = {
    "sm_active_pct": "SMs Active [Throughput %]",
    "sm_issue_pct": "SM Issue [Throughput %]",
    "tensor_active_pct": "Tensor Active [Throughput %]",
    "compute_warps_pct": "Compute Warps in Flight [Throughput %]",
    "dram_read_pct": "DRAM Read Bandwidth [Throughput %]",
    "dram_write_pct": "DRAM Write Bandwidth [Throughput %]",
    "pcie_rx_pct": "PCIe RX Throughput [Throughput %]",
    "pcie_tx_pct": "PCIe TX Throughput [Throughput %]",
    "gpc_clock_mhz": "GPC Clock Frequency [MHz]",
}


def summarize(capture):
    receipt = json.loads((capture / "receipt.json").read_text())
    if len(receipt["stop_codes"]) != 2 or any(receipt["stop_codes"].values()):
        raise ValueError("Two successful collector stops required")
    directory = Path(receipt.get("report_directory", capture)).resolve()
    devices, exports = {}, {}
    for group, selected in receipt["groups"].items():
        path = directory / (group + ".sqlite")
        with sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True) as db:
            if db.execute("SELECT COUNT(DISTINCT vmId) FROM TARGET_INFO_GPU").fetchone()[0] != 1:
                raise ValueError("This benchmark expects one host")
            inventory = {row[0]: row[1:] for row in db.execute(
                "SELECT id, uuid, name, busLocation FROM TARGET_INFO_GPU")}
            if db.execute("SELECT typeId, metricId FROM TARGET_INFO_GPU_METRICS "
                          "GROUP BY typeId, metricId HAVING COUNT(*) != 1").fetchall():
                raise ValueError("Ambiguous metric definitions")
            versions = dict(db.execute("SELECT name,value FROM META_DATA_EXPORT"))
            diagnostics = db.execute("SELECT severity,text FROM DIAGNOSTIC_EVENT").fetchall() if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='DIAGNOSTIC_EVENT'").fetchone() else []
            # Nsight 2025.6.3 exports uint32 clock Hz as signed integers above 2**31.
            value = ("CASE WHEN m.metricName = 'GPC Clock Frequency [MHz]' AND g.value < 0 "
                     "THEN g.value + 4294967296 ELSE g.value END")
            query = (f"SELECT g.typeId, m.metricName, COUNT(*), AVG({value}), MIN({value}), MAX({value}), "
                     "MIN(g.timestamp), MAX(g.timestamp) FROM GPU_METRICS g "
                     "JOIN TARGET_INFO_GPU_METRICS m ON g.typeId=m.typeId AND g.metricId=m.metricId "
                     "WHERE m.metricName IN (" + ",".join("?" for _ in METRICS) + ") "
                     "GROUP BY g.typeId,m.metricName")
            for type_id, name, count, mean, low, high, first, last in db.execute(query, list(METRICS.values())):
                gpu_id = type_id & 0xFF  # NVIDIA's documented GPU metrics event ID encoding.
                if str(gpu_id) not in selected:
                    raise ValueError("Unexpected device in counter samples")
                uuid, model, bus = inventory[gpu_id]
                uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
                if uuid not in UUIDS or count < 2 or last <= first:
                    raise ValueError("Expected training GPU and a nonempty sampling interval")
                row = devices.setdefault(uuid, {"gpu": UUIDS.index(uuid), "uuid": uuid,
                                               "model": model, "pci_bus": bus, "metrics": {}})
                key = next(key for key, value in METRICS.items() if value == name)
                # Nsight's SQLite clocks retain Hz; the shipped config applies 1e-6 for the MHz label.
                scale = 1e-6 if key == "gpc_clock_mhz" else 1
                row["metrics"][key] = {"mean": mean * scale, "min": low * scale, "max": high * scale,
                    "samples": count, "first_timestamp_ns": first, "last_timestamp_ns": last,
                    "achieved_frequency_hz": (count - 1) * 1e9 / (last - first)}
        exports[group] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "export_metadata": versions, "diagnostics": diagnostics}
    if set(devices) != set(UUIDS) or any(set(row["metrics"]) != set(METRICS) for row in devices.values()):
        raise ValueError("All nine metrics on all six training GPUs are required")
    result = {"scope": receipt["scope"], "capture": str(capture), "receipt": receipt,
              "exports": exports, "per_gpu": sorted(devices.values(), key=lambda row: row["gpu"]),
              "clock_decoding": "Unsigned 32-bit Hz restored before aggregation, then scaled to MHz",
              "limitations": [
                  "Sample means describe each GPU's exported observation window, not an exact time-weighted whole-loop average",
                  "SM and tensor active cycles are not FLOPS utilization or instruction counts",
                  "DRAM read/write percentages measure interface activity relative to sustained throughput; they are not DRAM GB/s",
                  "PCIe throughput percentages include protocol bytes and are not application payload rates",
                  "Integer exports quantize percentages; independent collectors have different window boundaries",
                  "GPU5 includes desktop activity; inspect exported diagnostics for missing data",
              ]}
    (capture / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    columns = ["sm_active_pct", "tensor_active_pct", "dram_read_pct", "dram_write_pct", "pcie_rx_pct", "pcie_tx_pct"]
    lines = ["# Observed GPU hardware metrics", "", result["scope"], "", "Sample mean percentages:", "",
             "| GPU | SM active | Tensor active | DRAM read | DRAM write | PCIe RX | PCIe TX |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["per_gpu"]:
        lines.append(f"| {row['gpu']} | " + " | ".join(f"{row['metrics'][key]['mean']:.2f}%" for key in columns) + " |")
    lines += ["", *["- " + note for note in result["limitations"]], "",
              "Per-GPU sample counts, achieved frequencies, clocks, issue/warp activity, extrema and diagnostics are in summary.json.", "",
              "[NVIDIA GPU metrics definitions](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics) · "
              "[NVIDIA export schema](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)", "",
              "Clock values restore unsigned 32-bit Hz before aggregation, then convert to MHz. "
              "[NVIDIA explanation of the signed export bug](https://forums.developer.nvidia.com/t/nsight-systems-gpc-frequency-profiling/360987).", ""]
    (capture / "summary.md").write_text("\n".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    after = summarize(args.capture.resolve())
    if args.before:
        before = json.loads((args.before / "summary.json").read_text())
        for key in ("sampling_source_sha256", "metric_configuration_sha256", "scope", "frequency_hz"):
            if before["receipt"][key] != after["receipt"][key]:
                raise ValueError("Counter sources, definitions or collection scopes differ")
        for group in after["exports"]:
            if before["exports"][group]["export_metadata"]["EXPORT_PRODUCT_VERSION"] != after["exports"][group]["export_metadata"]["EXPORT_PRODUCT_VERSION"]:
                raise ValueError("Nsight versions differ")
        changes = []
        for old, new in zip(before["per_gpu"], after["per_gpu"]):
            if old["uuid"] != new["uuid"]:
                raise ValueError("Counter device selection differs")
            changes.append({"gpu": new["gpu"], "uuid": new["uuid"], "mean_changes": {
                key: {"before": old["metrics"][key]["mean"], "after": new["metrics"][key]["mean"],
                      "difference": new["metrics"][key]["mean"] - old["metrics"][key]["mean"]} for key in METRICS}})
        (args.capture / "comparison.json").write_text(json.dumps(changes, indent=2) + "\n")
    print("Wrote " + str(args.capture / "summary.md"))


if __name__ == "__main__":
    main()
