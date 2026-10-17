"""Summarize vLLM Chrome traces without double-counting overlapping kernels."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics


def intervals_summary(intervals):
    if not intervals:
        return {"span_us": 0, "active_union_us": 0, "gaps_us": []}
    intervals = sorted(intervals)
    first, end = intervals[0]
    active = 0
    gaps = []
    begin = first
    for left, right in intervals[1:]:
        if left > end:
            active += end - begin
            gaps.append(left - end)
            begin = left
        end = max(end, right)
    active += end - begin
    return {"span_us": end - first, "active_union_us": active, "gaps_us": gaps}


def analyze(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as file:
        trace = json.load(file)
    devices = defaultdict(list)
    names = defaultdict(list)
    for event in trace["traceEvents"]:
        if event.get("ph") != "X" or event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        if event.get("dur", 0) <= 0:
            continue
        device = event.get("args", {}).get("device", event.get("pid"))
        devices[str(device)].append((event["ts"], event["ts"] + event["dur"]))
        names[(str(device), event["cat"], event["name"])].append(event["dur"])
    timings = {}
    for device, intervals in devices.items():
        row = intervals_summary(intervals)
        gaps = row.pop("gaps_us")
        row.update(gaps_count=len(gaps), max_gap_us=max(gaps, default=0),
                   active_union_fraction=row["active_union_us"] / row["span_us"])
        timings[device] = row
    operations = [{"device": device, "category": category, "name": name,
                   "count": len(times), "sum_us": sum(times),
                   "median_us": statistics.median(times)}
                  for (device, category, name), times in names.items()]
    return {"path": str(path.resolve()), "gpu_events": sum(len(v) for v in devices.values()),
            "device_intervals": timings,
            "operations": sorted(operations, key=lambda row: row["sum_us"], reverse=True),
            "scope": "Instrumented per-device trace; sums can overlap, NCCL kernels may wait. "
                     "Neither active fraction nor kernel sums establish useful MFU or an end-to-end speedup."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [analyze(path) for path in args.traces]
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    if not any(report["gpu_events"] for report in reports):
        raise RuntimeError("No CUDA activity captured; check profiler/CUPTI availability")
    print(json.dumps([{"path": r["path"], "devices": r["device_intervals"],
                       "largest_operations": r["operations"][:10]} for r in reports], indent=2))


if __name__ == "__main__":
    main()
