"""Summarize observed CUDA activity between the fixed-call sync markers."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from run import UUIDS, write


def union_ns(intervals, low, high):
    clipped = sorted((max(a, low), min(b, high)) for a, b in intervals
                     if a < high and b > low and b > a)
    total, end = 0, low
    for a, b in clipped:
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    capture = json.loads((output / "capture.json").read_text())
    if capture["status"] != "trace_process_complete" or capture["exit_code"] != 0:
        raise ValueError("Trace process did not complete successfully")
    result = json.loads((output / "result.json").read_text())
    if len(result["per_rank"]) != 6 or len(result["aggregate"]) != 1:
        raise ValueError("Expected six ranks and one timed fixed-call repetition")
    database = output / "trace.sqlite"
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = dict(connection.execute("SELECT id, value FROM StringIds"))
    devices = {r["id"]: dict(r) for r in connection.execute("SELECT id, name, uuid FROM TARGET_INFO_GPU")}
    diagnostics = [dict(r) for r in connection.execute(
        "SELECT e.severity, l.label, e.text, (e.globalPid >> 24) & 16777215 AS pid FROM DIAGNOSTIC_EVENT e "
        "LEFT JOIN ENUM_DIAGNOSTIC_SEVERITY_LEVEL l ON l.id=e.severity")]
    if any(r["label"] == "Error" for r in diagnostics):
        raise ValueError("Profiler diagnostics contain an error; inspect raw diagnostics")
    marker_pattern = re.compile(r"gpu_setup_phase\|repetition=(-?\d+)\|phase=(\w+)$")
    markers = defaultdict(dict)
    for row in connection.execute("SELECT start, globalTid, text, textId FROM NVTX_EVENTS"):
        label = row["text"] or strings.get(row["textId"], "")
        match = marker_pattern.fullmatch(label)
        if match:
            key = (int(match[1]), match[2])
            if key in markers[row["globalTid"]]:
                raise ValueError("Duplicate phase marker")
            markers[row["globalTid"]][key] = row["start"]
    if len(markers) != 6 or any(len(m) != 9 for m in markers.values()):
        raise ValueError("Expected exactly nine sync markers for each of six ranks")
    kernels = defaultdict(list)
    for row in connection.execute("SELECT start, end, deviceId, globalPid, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        kernels[row["deviceId"]].append((row["start"], row["end"], (row["globalPid"] >> 24) & 0xFFFFFF,
                                        strings[row["shortName"]]))
    copies = defaultdict(list)
    for row in connection.execute("SELECT start, end, deviceId, bytes, copyKind, srcKind, dstKind FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
        copies[row["deviceId"]].append(dict(row))
    memset = defaultdict(list)
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        for row in connection.execute("SELECT start, end, deviceId FROM CUPTI_ACTIVITY_KIND_MEMSET"):
            memset[row["deviceId"]].append((row["start"], row["end"]))
    apis = defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for row in connection.execute(f'SELECT start, end, globalTid, nameId FROM "{table}"'):
                if row["globalTid"] in markers:
                    apis[row["globalTid"]].append((row["start"], row["end"], strings[row["nameId"]]))
    copy_labels = dict(connection.execute("SELECT id, label FROM ENUM_CUDA_MEMCPY_OPER"))
    memory_labels = dict(connection.execute("SELECT id, label FROM ENUM_CUDA_MEM_KIND"))
    rows = []
    for rank, uuid in enumerate(UUIDS):
        device_ids = [i for i, d in devices.items() if d["uuid"] == uuid.removeprefix("GPU-")]
        if len(device_ids) != 1:
            raise ValueError("Cannot match the selected GPU UUID to one trace device")
        device_id = device_ids[0]
        pids = {k[2] for k in kernels[device_id]}
        matching = [(tid, marks) for tid, marks in markers.items() if (tid >> 24) & 0xFFFFFF in pids]
        if len(matching) != 1:
            raise ValueError("Cannot match one marked training process to this GPU")
        tid, marks = matching[0]
        phase_bounds = [("forward", "step_start", "forward_end"),
                        ("backward", "forward_end", "backward_end"),
                        ("validation_optimizer", "backward_end", "step_end"),
                        ("whole_step", "step_start", "step_end")]
        rank_result = next(r for r in result["per_rank"] if r["rank"] == rank)
        marker_receipt = json.loads((output / f"trace-markers-rank{rank}.json").read_text())
        if len(marker_receipt["marks"]) != 9 or marker_receipt["training_source_sha256"] != result["benchmark_source_sha256"]:
            raise ValueError("Worker marker receipt does not match the numeric source")
        observed_step = (marks[1, "step_end"] - marks[1, "step_start"]) / 1e9
        if abs(observed_step - rank_result["rows"][1]["step_seconds"]) > 0.01:
            raise ValueError("Trace marker duration disagrees with worker timing")
        for phase, first, last in phase_bounds:
            low, high = marks[1, first], marks[1, last]
            if high <= low:
                raise ValueError("Invalid phase order")
            compute = [(a, b) for a, b, _, name in kernels[device_id] if not name.lower().startswith("nccl")]
            nccl = [(a, b) for a, b, _, name in kernels[device_id] if name.lower().startswith("nccl")]
            copy_intervals = [(c["start"], c["end"]) for c in copies[device_id]]
            groups = {"non_nccl_kernels": compute, "nccl_kernels": nccl,
                      "cuda_memcpy": copy_intervals, "cuda_memset": memset[device_id]}
            union = {name: union_ns(intervals, low, high) for name, intervals in groups.items()}
            all_union = union_ns([interval for intervals in groups.values() for interval in intervals], low, high)
            top_kernels, top_apis = defaultdict(int), defaultdict(int)
            for a, b, _, name in kernels[device_id]:
                top_kernels[name] += max(0, min(b, high) - max(a, low))
            for a, b, name in apis[tid]:
                top_apis[name] += max(0, min(b, high) - max(a, low))
            copy_stats = defaultdict(lambda: {"count": 0, "bytes": 0, "summed_gpu_duration_ns": 0})
            crossing = 0
            for c in copies[device_id]:
                if c["start"] < high and c["end"] > low:
                    if c["start"] < low or c["end"] > high:
                        crossing += 1
                        continue
                    name = f'{copy_labels[c["copyKind"]]} ({memory_labels[c["srcKind"]]}→{memory_labels[c["dstKind"]]})'
                    stats = copy_stats[name]
                    stats["count"] += 1
                    stats["bytes"] += c["bytes"]
                    stats["summed_gpu_duration_ns"] += c["end"] - c["start"]
            for stats in copy_stats.values():
                duration = stats["summed_gpu_duration_ns"]
                stats["payload_gb_per_summed_gpu_second"] = stats["bytes"] / duration if duration else None
            rows.append({"rank": rank, "gpu_uuid": uuid, "device_id": device_id,
                         "phase": phase, "start_ns": low, "end_ns": high, "wall_seconds": (high-low)/1e9,
                         "observed_union_seconds": {k: v/1e9 for k,v in union.items()},
                         "observed_union_pct_of_wall": {k:100*v/(high-low) for k,v in union.items()},
                         "no_captured_gpu_activity_seconds": ((high-low)-all_union)/1e9,
                         "no_captured_gpu_activity_pct_of_wall": 100*((high-low)-all_union)/(high-low),
                         "compute_nccl_overlap_seconds": (union["non_nccl_kernels"]+union["nccl_kernels"]-union_ns(compute+nccl,low,high))/1e9,
                         "main_thread_cuda_api_union_seconds": union_ns([(a,b) for a,b,_ in apis[tid]],low,high)/1e9,
                         "top_kernel_summed_seconds": sorted(((k,v/1e9) for k,v in top_kernels.items() if v),key=lambda x:-x[1])[:10],
                         "top_main_thread_api_summed_seconds": sorted(((k,v/1e9) for k,v in top_apis.items() if v),key=lambda x:-x[1])[:10],
                         "copy_payloads": dict(copy_stats), "boundary_crossing_copies_excluded_from_bytes": crossing})
    training_pids = sorted({(tid >> 24) & 0xFFFFFF for tid in markers})
    summary = {"scope": "One profiled timed fixed call per rank; warmup/setup excluded by sync markers; not full CURRENT or a driver timing arm",
               "capture": capture, "diagnostics": diagnostics, "per_rank_phase": rows,
               "training_pids": training_pids,
               "event_counts": {table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                                for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_RUNTIME", "NVTX_EVENTS")},
               "source_sha256": {name: digest(output/name) for name in ("capture.json","result.json","trace.sqlite")},
               "analyzer_sha256": digest(Path(__file__)),
               "limitations": ["Group unions overlap and must not be added; summed kernel/API times are separate ranking metrics",
                   "No captured GPU activity is not proof of a CPU bottleneck; CPU stacks and scheduling are not sampled",
                   "NCCL kernel duration includes communication and possible waiting; it is not a PCIe byte rate",
                   "CUDA memcpy payloads exclude NCCL accesses to mapped host memory and are not total PCIe or DRAM traffic",
                   "Profiler diagnostics limit complete-coverage claims; instrumentation affects timing"]}
    write(output / "timeline-summary.json", summary)
    lines = ["# Fixed-call host-path CUDA timeline", "", summary["scope"], "",
             "Groups can overlap; their percentages are not additive. No-activity means no captured kernel/copy/memset, not proven CPU idleness.", "",
             "| GPU | Step s | Non-NCCL kernels % | NCCL kernels % | CUDA copies % | No captured GPU activity % |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["phase"] == "whole_step":
            pct = row["observed_union_pct_of_wall"]
            lines.append(f'| {row["rank"]} | {row["wall_seconds"]:.3f} | {pct["non_nccl_kernels"]:.2f} | {pct["nccl_kernels"]:.2f} | {pct["cuda_memcpy"]:.2f} | {row["no_captured_gpu_activity_pct_of_wall"]:.2f} |')
    lines.extend(["", *[f'- {x}' for x in summary["limitations"]], "", "Training-process profiler warnings:", ""])
    warnings = defaultdict(int)
    for diagnostic in diagnostics:
        if diagnostic["label"] == "Warning" and diagnostic["pid"] in training_pids:
            warnings[diagnostic["text"]] += 1
    lines.extend(f'- {text} ({count} processes)' for text, count in warnings.items())
    lines.extend(["", "Warnings from other traced child processes remain in the JSON and raw SQLite; all six training processes have all nine sync markers."])
    (output/"timeline-summary.md").write_text("\n".join(lines)+"\n")
    print(f"Validated six ranks and timed phase boundaries: {output / 'timeline-summary.md'}")


if __name__ == "__main__":
    main()
