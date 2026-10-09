"""Condense diagnostic PyTorch traces without adding overlapping kernel durations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def union(intervals):
    total = 0
    end = None
    for start, stop in sorted(intervals):
        if end is None or start >= end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = max(end, stop) if end is not None else stop
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = json.loads((args.run / "result.json").read_text())
    repetition = result.get("profiled_repetition") or 0
    reports = []
    for path in sorted(args.run.glob("rank*.trace.json")):
        events = json.loads(path.read_text())["traceEvents"]
        kernels, copies, names = [], defaultdict(list), defaultdict(lambda: [0, 0.])
        ranges = [e for e in events if e.get("cat") == "user_annotation" and e.get("name", "").startswith("SFT/")]
        for event in events:
            if "dur" not in event or event.get("ph") != "X":
                continue
            interval = (event["ts"], event["ts"] + event["dur"])
            if event.get("cat") == "kernel":
                kernels.append(interval)
                names[event["name"]][0] += 1
                names[event["name"]][1] += event["dur"] / 1e6
            elif event.get("cat") == "gpu_memcpy":
                copies[event["name"]].append((interval, event.get("args", {}).get("bytes", 0)))
        first = min(e["ts"] for e in ranges)
        last = max(e["ts"] + e["dur"] for e in ranges)
        span = (last - first) / 1e6
        reports.append({"trace": str(path), "diagnostic_host_phase_span_seconds": span,
            "kernel_union_seconds": union(kernels) / 1e6,
            "top_summed_kernel_times": sorted([{"kernel": name, "launches": count, "summed_seconds": duration}
                for name, (count, duration) in names.items()], key=lambda x: x["summed_seconds"], reverse=True)[:20],
            "copies": {name: {"payload_bytes": sum(size for _, size in values),
                "copy_union_seconds": union([interval for interval, _ in values]) / 1e6,
                "payload_gb_s_over_diagnostic_host_window": sum(size for _, size in values) / span / 1e9}
                for name, values in copies.items()},
            "scope": ("profiled warmup" if repetition == 0 else f"profiled update {repetition}") + "; transfers are copy-event payload, not physical DRAM/PCIe bus traffic; kernel sums can overlap; excludes unprofiled performance repetitions"})
    output = args.run / "profile-summary.json"
    with output.open("x") as file:
        file.write(json.dumps(reports, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
