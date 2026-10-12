"""Read actual CURRENT Nsight windows; report overlapping activity and copies."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3

from run import UUIDS, write
from summarize_training_trace import union_ns, digest

MARKER = re.compile(r"gpu_setup_current\|rank=(\d+)\|round=(\d+)\|tokens=(\d+)$")
STAGING = {"copy_dense_operand", "stage_dense_operand", "shared_native_prepared"}


def copy_attribution(copies, apis, details):
    """Join CUDA correlation IDs to the innermost selected CPU staging range."""
    by_thread, call_by_thread = defaultdict(list), defaultdict(list)
    for detail in details:
        if detail["function"] in STAGING:
            by_thread[detail["globalTid"]].append(detail)
    for api in apis:
        call_by_thread[api["globalTid"]].append(api)
    matched = {}
    for tid, calls in call_by_thread.items():
        ranges = sorted(by_thread[tid], key=lambda row: row["start"])
        active, index = [], 0
        for api in sorted(calls, key=lambda row: row["start"]):
            while index < len(ranges) and ranges[index]["start"] <= api["start"]:
                active.append(ranges[index]); index += 1
            active = [row for row in active if row["end"] >= api["start"]]
            eligible = [row for row in active if row["end"] >= api["end"]]
            if eligible:
                selected = min(eligible, key=lambda row: row["end"] - row["start"])
                matched[api["correlationId"]] = selected["function"]
    totals = defaultdict(lambda: {"copies": 0, "bytes": 0, "summed_copy_seconds": 0})
    for copy in copies:
        label = matched.get(copy["correlationId"], "other_or_unattributed")
        item = totals[label + ":" + copy["direction"]]
        item["copies"] += 1; item["bytes"] += copy["bytes"]
        item["summed_copy_seconds"] += (copy["end"] - copy["start"]) / 1e9
    return dict(totals)


def read_rank(directory, rank):
    database = directory / f"rank{rank}.sqlite"
    capture = json.loads((directory / f"capture-rank{rank}.json").read_text())
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = dict(connection.execute("SELECT id,value FROM StringIds"))
    diagnostics = [dict(row) for row in connection.execute(
        "SELECT e.severity,l.label,e.text FROM DIAGNOSTIC_EVENT e LEFT JOIN ENUM_DIAGNOSTIC_SEVERITY_LEVEL l ON l.id=e.severity")]
    if any(row["label"] == "Error" for row in diagnostics):
        raise ValueError(f"Profiler error on rank{rank}; inspect diagnostics")
    devices = [dict(row) for row in connection.execute("SELECT id,name,uuid FROM TARGET_INFO_GPU")]
    selected = [row for row in devices if row["uuid"] == UUIDS[rank].removeprefix("GPU-")]
    assert len(selected) == 1
    device = selected[0]
    epoch = connection.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    windows, details = {}, []
    for row in connection.execute("SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS"):
        label = row["text"] or strings.get(row["textId"], "")
        match = MARKER.fullmatch(label)
        if match:
            assert int(match[1]) == rank and int(match[2]) not in windows and row["end"] is not None
            windows[int(match[2])] = {"start": row["start"], "end": row["end"], "tokens": int(match[3]), "label": label,
                                     "globalTid": row["globalTid"]}
        elif label.startswith("gpu_setup_detail|") and row["end"] is not None:
            fields = dict(part.split("=", 1) for part in label.split("|")[1:] if "=" in part)
            details.append({**dict(row), **fields})
    assert set(windows) == {2, 3}
    kernels = [dict(row) for row in connection.execute(
        "SELECT start,end,deviceId,globalPid,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (device["id"],))]
    assert kernels and {(row["globalPid"] >> 24) & 0xFFFFFF for row in kernels} == {capture["worker_pid"]}
    groups = {"compute": [], "nccl": [], "copy": []}
    for kernel in kernels:
        kernel["name"] = strings[kernel["shortName"]]
        category = "nccl" if "nccl" in kernel["name"].lower() else "compute"
        groups[category].append((kernel["start"], kernel["end"]))
    copy_labels = dict(connection.execute("SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER"))
    memory_labels = dict(connection.execute("SELECT id,label FROM ENUM_CUDA_MEM_KIND"))
    copies = [dict(row) for row in connection.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=?", (device["id"],))]
    for copy in copies:
        copy.update(direction=copy_labels[copy["copyKind"]], source=memory_labels[copy["srcKind"]], destination=memory_labels[copy["dstKind"]])
        groups["copy"].append((copy["start"], copy["end"]))
    memset = []
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        memset = [tuple(row) for row in connection.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE deviceId=?", (device["id"],))]
    apis = []
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            apis.extend({**dict(row), "name": strings[row["nameId"]], "table": table} for row in connection.execute(
                f"SELECT start,end,globalTid,nameId,correlationId,callchainId FROM {table}"))
    cpu = json.loads(Path(capture["cpu_trace"]).read_text())
    clock_checks = []
    for label in (capture["cpu_slice_label"],):
        markers = [dict(row) for row in connection.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (label,))]
        assert len(markers) == 1
        window = markers[0]
        cpu_marks = [event for event in cpu["traceEvents"] if event.get("name") == label and event.get("ph") == "X"]
        assert len(cpu_marks) == 1
        start = cpu["baseTimeNanoseconds"] + round(cpu_marks[0]["ts"] * 1000)
        delta = start - (epoch + window["start"])
        assert abs(delta) < 50_000_000, "Independent Nsight and CPU trace clocks disagree"
        clock_checks.append({"label": label, "cpu_vs_nsys_range_start_delta_ns": delta})
    del cpu
    phases = []
    bounds = [("round2", windows[2]["start"], windows[2]["end"]),
              ("round3", windows[3]["start"], windows[3]["end"]),
              ("whole_window", windows[2]["start"], windows[3]["end"])]
    for round_id, window in sorted(windows.items()):
        loss = [detail for detail in details if detail["function"] == "paper_segment_loss"
                and window["start"] <= detail["start"] < detail["end"] <= window["end"]]
        if loss:
            stop = max(detail["end"] for detail in loss)
            bounds[-1:-1] = [(f"round{round_id}_forward_loss_host_range", window["start"], stop),
                             (f"round{round_id}_post_loss_backward_checks", stop, window["end"])]
    for name, low, high in bounds:
        duration = high - low
        selected_copies = [row for row in copies if low <= row["start"] < high]
        traffic = defaultdict(lambda: {"events": 0, "bytes": 0, "summed_event_seconds": 0, "crosses_host_range_end": 0})
        for copy in selected_copies:
            item = traffic[copy["direction"] + ":" + copy["source"] + "→" + copy["destination"]]
            item["events"] += 1; item["bytes"] += copy["bytes"]
            item["summed_event_seconds"] += (copy["end"] - copy["start"]) / 1e9
            item["crosses_host_range_end"] += int(copy["end"] > high)
        for item in traffic.values():
            item["event_weighted_GB_per_second"] = item["bytes"] / item["summed_event_seconds"] / 1e9 if item["summed_event_seconds"] else None
        busy = union_ns([*groups["compute"], *groups["nccl"], *groups["copy"], *memset], low, high)
        phases.append({"name": name, "seconds": duration / 1e9,
            "utc_start_ns": epoch + low, "utc_end_ns": epoch + high,
            "coverage_pct": {key: 100 * union_ns(intervals, low, high) / duration for key, intervals in groups.items()},
            "any_captured_gpu_work_pct": 100 * busy / duration, "no_captured_gpu_work_pct": 100 * (duration - busy) / duration,
            "cuda_copy_payload": dict(traffic)})
    api_totals = defaultdict(lambda: {"calls": 0, "summed_host_seconds": 0, "calls_with_backtrace": 0})
    low, high = bounds[-1][1:]
    kernel_totals = defaultdict(lambda: {"launches": 0, "summed_gpu_seconds": 0})
    family_intervals = defaultdict(list)
    family_totals = defaultdict(lambda: {"launches": 0, "summed_gpu_seconds": 0})
    for kernel in kernels:
        if low <= kernel["start"] < high:
            item = kernel_totals[kernel["name"]]
            item["launches"] += 1
            item["summed_gpu_seconds"] += (kernel["end"] - kernel["start"]) / 1e9
            name = kernel["name"].lower()
            family = ("attention_backward_fp32" if "fmha_cutlassb_f32" in name else
                      "attention_forward_fp32" if "fmha_cutlassf_f32" in name else
                      "marlin" if "marlin" in name else
                      "nccl" if "nccl" in name else "other_compute")
            family_intervals[family].append((kernel["start"], kernel["end"]))
            item = family_totals[family]
            item["launches"] += 1
            item["summed_gpu_seconds"] += (kernel["end"] - kernel["start"]) / 1e9
    for family, item in family_totals.items():
        covered = union_ns(family_intervals[family], low, high) / 1e9
        item["union_gpu_seconds"] = covered
        item["wall_coverage_pct"] = 100 * covered / ((high - low) / 1e9)
        item["summed_duration_per_covered_second"] = item["summed_gpu_seconds"] / covered if covered else None
    for api in apis:
        if low <= api["start"] < high:
            item = api_totals[api["name"]]
            item["calls"] += 1; item["summed_host_seconds"] += (api["end"] - api["start"]) / 1e9
            item["calls_with_backtrace"] += int(bool(api["callchainId"]))
    detail_totals = defaultdict(lambda: {"calls": 0, "summed_host_seconds": 0})
    for detail in details:
        item = detail_totals[detail["function"]]
        item["calls"] += 1; item["summed_host_seconds"] += (detail["end"] - detail["start"]) / 1e9
    osrt_totals = defaultdict(lambda: {"calls": 0, "summed_host_seconds": 0})
    if "OSRT_API" in tables:
        for event in connection.execute("SELECT start,end,nameId FROM OSRT_API WHERE globalTid=? AND start>=? AND start<?",
                                        (windows[2]["globalTid"], low, high)):
            item = osrt_totals[strings[event["nameId"]]]
            item["calls"] += 1; item["summed_host_seconds"] += (event["end"] - event["start"]) / 1e9
    row = {"rank": rank, "gpu": device, "worker_pid": capture["worker_pid"], "rounds": capture["rounds"],
           "trace_clock_checks": clock_checks, "phases": phases, "selected_python_ranges": dict(detail_totals),
           "copy_staging_attribution": copy_attribution([copy for copy in copies if low <= copy["start"] < high], apis, details),
           "kernel_launches": sum(item["launches"] for item in kernel_totals.values()),
           "kernel_families": dict(family_totals),
           "top_kernel_time": sorted(({"name": key, **value} for key, value in kernel_totals.items()),
                                     key=lambda value: value["summed_gpu_seconds"], reverse=True)[:30],
           "top_kernel_launch_count": sorted(({"name": key, **value} for key, value in kernel_totals.items()),
                                             key=lambda value: value["launches"], reverse=True)[:30],
           "top_main_thread_os_runtime": sorted(({"name": key, **value} for key, value in osrt_totals.items()),
                                                 key=lambda value: value["summed_host_seconds"], reverse=True)[:20],
           "top_cuda_api_host_time": sorted(({"name": key, **value} for key, value in api_totals.items()),
                                           key=lambda value: value["summed_host_seconds"], reverse=True)[:20],
           "top_cpu_operations": capture["top_cpu_operations"], "cpu_trace_scope": capture["cpu_trace_scope"], "diagnostics": diagnostics,
           "export_metadata": dict(connection.execute("SELECT name,value FROM META_DATA_EXPORT")),
           "database": {"path": str(database), "sha256": digest(database)}}
    connection.close()
    return row, {"rank": rank, "epoch": epoch, "groups": groups, "low": low, "high": high}


def plot(output, timeline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    origin = min(row["epoch"] + row["low"] for row in timeline)
    colors = {"compute": "#178452", "copy": "#d8881d", "nccl": "#7352b7"}
    fig, axes = plt.subplots(6, 1, figsize=(17, 11), sharex=True)
    for axis, row in zip(axes, timeline):
        for lane, (group, intervals) in enumerate(row["groups"].items()):
            # Merge gaps ≤1ms for readable plotting only; numeric summaries use exact events.
            merged = []
            for start, end in sorted(intervals):
                start, end = max(start, row["low"]), min(end, row["high"])
                if end <= start: continue
                if merged and start <= merged[-1][1] + 1_000_000:
                    merged[-1][1] = max(merged[-1][1], end)
                else: merged.append([start, end])
            bars = [((row["epoch"] + start - origin) / 1e9, (end - start) / 1e9) for start, end in merged]
            axis.broken_barh(bars, (lane - .35, .7), facecolors=colors[group])
        axis.set_yticks(range(3), ["compute", "NCCL", "copy"])
        axis.set_ylabel(f"GPU{row['rank']}", rotation=0, labelpad=28)
        axis.grid(axis="x", alpha=.2)
    axes[-1].set_xlabel("Seconds from earliest captured round2 start, aligned by host UTC clocks")
    fig.suptitle("Actual CURRENT eight/async/SYS rounds2–3 — captured GPU activity\nSeparate lanes overlap; NCCL residency includes waiting; gaps do not identify a CPU cause", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(output / "timeline.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    validation = json.loads((output / "profile-validation.json").read_text())
    assert validation["status"] == "pass_actual_CURRENT_profile_with_original_exact_gates"
    if (output / "deep-summary.json").exists(): raise FileExistsError("Summary already exists")
    inputs = json.loads((output / "inputs.json").read_text())
    directory = Path(inputs["artifact"]) / "deep-profile"
    rows, timeline = [], []
    for rank in range(6):
        row, intervals = read_rank(directory, rank); rows.append(row); timeline.append(intervals)
    aggregate_low = min(row["phases"][-1]["utc_start_ns"] for row in rows)
    aggregate_high = max(row["phases"][-1]["utc_end_ns"] for row in rows)
    aggregate_traffic = defaultdict(int)
    for row in rows:
        for key, traffic in row["phases"][-1]["cuda_copy_payload"].items():
            aggregate_traffic[key.split(":", 1)[0]] += traffic["bytes"]
    report = {"status": "actual_CURRENT_bounded_deep_trace_summarized", "validation_sha256": digest(output / "profile-validation.json"),
              "analysis_source_sha256": digest(Path(__file__).resolve()),
              "scope": "Actual CURRENT rounds2–3 within a fully closed and original-exact24-round eight/async/SYS replay",
              "per_rank": rows, "speed_comparison_admissible": False,
              "aggregate_capture_span": {"utc_start_ns": aggregate_low, "utc_end_ns": aggregate_high,
                  "seconds": (aggregate_high - aggregate_low) / 1e9,
                  "selected_copy_bytes_by_direction": dict(aggregate_traffic),
                  "selected_copy_payload_GB_per_span_second": {key: size / (aggregate_high - aggregate_low) for key, size in aggregate_traffic.items()},
                  "scope": "Copies starting in each rank's host window divided by the enclosing six-rank UTC span; excludes NCCL, protocol overhead and uncaptured operations. Not an integrated PCIe bus counter."},
              "limitations": ["Tracing adds overhead; GPU groups overlap and must not be added.",
                  "NCCL residency includes waiting; no GPU activity is not proof of a CPU bottleneck.",
                  "Copy payload counts events starting inside the host window, with boundary spills recorded; excludes NCCL traffic.",
                  "Copy rates use payload divided by summed event duration, not integrated or whole-window PCIe bandwidth.",
                  "Forward/backward subwindows use observed host loss-return boundaries; asynchronous GPU operations can cross them.",
                  "CPU/API/range durations can overlap or nest across threads and must not be summed as a time partition.",
                  "Kernel family labels identify recorded names. Family union coverage overlaps; summed durations can exceed wall time with concurrent streams and do not measure executed FLOPs.",
                  "CUDA correlation IDs plus nested NVTX CPU ranges attribute selected staging copies; other copies remain unattributed.",
                  "PyTorch CPU operators cover only one first native MLP forward; CUDA/NVTX/API events cover both rounds.",
                  "Timeline rendering merges gaps≤1ms; numeric coverage uses exact event intervals.",
                  "CPU hardware scheduling/instruction samples and CUDA API backtraces were unavailable; PyTorch Python stack tracing is disabled to preserve the selective Python annotation hook."]}
    plot(output, timeline)
    write(output / "deep-summary.json", report)
    lines = ["# Actual CURRENT bounded deep profile", "", report["scope"], "",
             "All original exact-gradient/state gates passed. Profiled timing is diagnostic.", "",
             "|GPU|Window s|Compute %|NCCL %|Copy %|No captured work %|", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        phase = row["phases"][-1]; coverage = phase["coverage_pct"]
        lines.append(f"|{row['rank']}|{phase['seconds']:.3f}|{coverage['compute']:.2f}|{coverage['nccl']:.2f}|{coverage['copy']:.2f}|{phase['no_captured_gpu_work_pct']:.2f}|")
    lines += ["", "These groups overlap. NCCL residency includes waiting.", "",
              "|GPU|Tokens in rounds2–3|Kernel launches|FP32 attention backward coverage %|FP32 attention backward summed s|", "|---|---:|---:|---:|---:|"]
    for row in rows:
        family = row["kernel_families"].get("attention_backward_fp32", {})
        lines.append(f"|{row['rank']}|{sum(part['tokens'] for part in row['rounds'])}|{row['kernel_launches']}|{family.get('wall_coverage_pct', 0):.2f}|{family.get('summed_gpu_seconds', 0):.3f}|")
    lines += ["", "Attention kernel summed seconds can exceed wall time because eight streams overlap. The recorded FP32 kernel family is distinct from the large BF16 GEMM used for the hardware reference.", "",
              "|GPU|Pageable H2D GB|Pageable H2D event GB/s|Pageable D2H GB|Pageable D2H event GB/s|", "|---|---:|---:|---:|---:|"]
    for row in rows:
        copies = row["phases"][-1]["cuda_copy_payload"]
        h2d = copies.get("Host-to-Device:Pageable→Device", {})
        d2h = copies.get("Device-to-Host:Device→Pageable", {})
        lines.append(f"|{row['rank']}|{h2d.get('bytes', 0)/1e9:.3f}|{h2d.get('event_weighted_GB_per_second', 0):.2f}|{d2h.get('bytes', 0)/1e9:.3f}|{d2h.get('event_weighted_GB_per_second', 0):.2f}|")
    lines += ["", "Event rates divide payload by summed copy durations. They exclude NCCL and do not measure the bus continuously over a step.", "",
              f"Across the enclosing six-rank span of {(aggregate_high - aggregate_low)/1e9:.3f}s, captured H2D payload was {aggregate_traffic['Host-to-Device']/1e12:.3f}TB and D2H payload was {aggregate_traffic['Device-to-Host']/1e12:.3f}TB. This is a bounded CUDA copy payload count, not all bus traffic.", "",
              "|GPU|MLP dense H2D GB|Other dense H2D GB|Prepared q/scales H2D GB|", "|---|---:|---:|---:|"]
    for row in rows:
        staged = row["copy_staging_attribution"]
        amounts = [staged.get(name + ":Host-to-Device", {}).get("bytes", 0)/1e9
                   for name in ("copy_dense_operand", "stage_dense_operand", "shared_native_prepared")]
        lines.append(f"|{row['rank']}|{amounts[0]:.3f}|{amounts[1]:.3f}|{amounts[2]:.3f}|")
    lines += ["", "Staging attribution uses CUDA correlation IDs and the innermost selected NVTX call. Other copies remain unattributed.", "",
              f"![Aligned GPU timeline]({output / 'timeline.png'})", "", "Scope limits:", ""]
    lines += ["- " + note for note in report["limitations"]]
    (output / "deep-summary.md").write_text("\n".join(lines) + "\n")
    print("Actual CURRENT traces summarized with preserved exact full-update gates")


if __name__ == "__main__":
    main()
