"""Correlate a profiled allreduce with simultaneous device activity by UTC."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics

from counter_windows import NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    trace_path = args.run / f"rank{args.rank}.trace.json"
    trace = json.loads(trace_path.read_text())
    result = json.loads((args.run / "result.json").read_text())
    kernels = [e for e in trace["traceEvents"] if e.get("cat") == "kernel" and
               "ncclDevKernel_AllReduce" in e.get("name", "")]
    if not kernels or any(e["args"].get("dtype") != "BFloat16" for e in kernels):
        raise ValueError("This diagnostic requires captured BF16 allreduce kernels")
    kernel = max(kernels, key=lambda e: e["dur"])
    start = trace["baseTimeNanoseconds"] + round(kernel["ts"] * 1000)
    end = start + round(kernel["dur"] * 1000)
    repetition = result.get("profiled_repetition") or 0
    update = result["per_rank"][args.rank]["rows"][repetition]
    if not (datetime.fromisoformat(update["started_utc"]).timestamp() * 1e9 <= start < end <=
            datetime.fromisoformat(update["ended_utc"]).timestamp() * 1e9):
        raise ValueError("Trace epoch does not place the kernel inside the recorded profiled update")
    capture_path = args.run / "hardware-metrics/summary.json"
    capture = json.loads(capture_path.read_text())
    sources = [trace_path, capture_path, args.run / "result.json"]
    rows = []
    for group, export in capture["exports"].items():
        path = Path(export["path"])
        sources.append(path)
        with sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True) as db:
            epoch, = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()
            inventory = {("GPU-" + u if not u.startswith("GPU-") else u): gpu
                         for gpu, u in db.execute("SELECT id,uuid FROM TARGET_INFO_GPU")}
            for uuid in result["uuids"]:
                gpu = inventory[uuid]
                if str(gpu) not in capture["receipt"]["groups"][group]:
                    continue
                definitions = {name: (type_id, metric_id) for type_id, metric_id, name in db.execute(
                    "SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS") if type_id & 0xff == gpu}
                metrics = {}
                for key in ("tensor_active_pct", "dram_read_pct", "pcie_rx_pct", "pcie_tx_pct"):
                    type_id, metric_id = definitions[NAMES[key]]
                    selected = db.execute("SELECT timestamp,value FROM GPU_METRICS WHERE typeId=? AND metricId=? "
                        "AND timestamp BETWEEN ? AND ? ORDER BY timestamp",
                        (type_id, metric_id, start - epoch - 700_000_000, end - epoch + 100_000_000)).fetchall()
                    samples = [{"seconds_from_allreduce_start": (epoch + ts - start) / 1e9, "value": v}
                               for ts, v in selected]
                    during = [s["value"] for s in samples if 0 <= s["seconds_from_allreduce_start"] <= (end - start) / 1e9]
                    if len(during) < 3:
                        raise ValueError("Insufficient overlapping device samples")
                    metrics[key] = {"mean_during_kernel": statistics.mean(during), "samples": samples}
                rows.append({"physical_gpu": gpu, "uuid": uuid, "metrics": metrics})
    rows.sort(key=lambda r: r["physical_gpu"])
    if len(rows) != result["world_size"]:
        raise ValueError("Counter exports do not cover the selected training GPUs")
    scope = "profiled warmup" if repetition == 0 else f"profiled update {repetition} after warmup and {repetition - 1} unprofiled updates"
    report = {"scope": scope + "; simultaneous Nsight sample observations; profiler can perturb timings",
        "timestamp_conversion": "Torch baseTimeNanoseconds + ts * 1000; Nsight utcEpochNs + timestamp",
        "profiled_rank": args.rank, "profiled_repetition": repetition, "kernel": kernel["name"], "kernel_seconds": (end - start) / 1e9,
        "allreduce_bf16_payload_bytes": kernel["args"]["In msg nelems"] * 2,
        "kernel_selection": "Longest observed allreduce kernel; durations include waiting and may overlap other work",
        "collectives": [{"kernel_seconds": e["dur"] / 1e6, "payload_bytes": e["args"]["In msg nelems"] * 2,
                          "sequence": e["args"]["Seq"]} for e in kernels],
        "per_gpu": rows,
        "inference": "Low tensor activity on the allreduce GPU while peers compute is consistent with arrival waiting. Kernel duration includes waiting and does not measure wire-transfer time.",
        "limits": "Profiling perturbs execution. Device activity percentages do not measure FLOPs or DRAM payload bytes; PCIe percentages include protocol bytes and integer quantization.",
        "evidence": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]}
    with (args.run / "collective-wait-analysis.json").open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    palette = ["#2673b8", "#8561c5", "#2fa783", "#d78031", "#92732c", "#d4546f"]
    for axis, key, name in zip(axes, ("tensor_active_pct", "dram_read_pct"), ("Tensor activity (%)", "DRAM read interface activity (%)")):
        for row in rows:
            samples = row["metrics"][key]["samples"]
            index = row["physical_gpu"]
            axis.plot([s["seconds_from_allreduce_start"] for s in samples], [s["value"] for s in samples],
                      color=palette[index], linewidth=1.2, label=f"GPU{index} · {'5090' if index in (0,1,5) else '4090'}")
        axis.axvspan(0, report["kernel_seconds"], color="#c3d6e8", alpha=.25)
        axis.axvline(0, color="#52687e", linestyle="--", linewidth=1)
        axis.axvline(report["kernel_seconds"], color="#52687e", linestyle="--", linewidth=1)
        axis.set_ylabel(name)
        axis.set_ylim(0, 100)
        axis.grid(alpha=.2)
    axes[0].legend(ncol=3, loc="upper left", fontsize=9)
    axes[1].set_xlabel(f"Seconds from GPU{args.rank} allreduce start; shaded interval = kernel lifetime, including waiting")
    fig.suptitle("Gemma E2B SFT · " + scope + f" · longest of {len(kernels)} allreduces", fontsize=12)
    fig.savefig(args.run / "collective-wait-preview.png", dpi=150)
    print(json.dumps({"kernel_seconds": report["kernel_seconds"], "payload_bytes": report["allreduce_bf16_payload_bytes"],
        "activity": [{"gpu": r["physical_gpu"], **{k:v["mean_during_kernel"] for k,v in r["metrics"].items()}} for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
