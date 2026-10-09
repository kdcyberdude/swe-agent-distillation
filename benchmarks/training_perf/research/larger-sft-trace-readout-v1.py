"""CPU-only, streaming readout of a completed selected-rank 31B SFT trace."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

import ijson


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return {"path": str(path.resolve()), "sha256": value.hexdigest(), "bytes": path.stat().st_size}


def events(path):
    with path.open("rb") as stream:
        yield from ijson.items(stream, "traceEvents.item", use_float=True)


def merged(intervals):
    result = []
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        if not result or start > result[-1][1]:
            result.append([start, stop])
        else:
            result[-1][1] = max(result[-1][1], stop)
    return result


def union_us(intervals):
    return sum(stop - start for start, stop in merged(intervals))


def interval(event):
    return event["ts"], event["ts"] + event["dur"]


def launch_phase(event, phases):
    # This attributes the host launch; it never attributes a kernel by GPU overlap.
    matches = [p for p in phases if event["pid"] == p["pid"] and
               p["ts"] <= event["ts"] < p["ts"] + p["dur"]]
    return min(matches, key=lambda p: p["dur"])["name"] if matches else "unattributed"


def family(name):
    text = name.lower()
    if "nccl" in text:
        return "NCCL"
    if "repack" in text or "permute" in text:
        return "packing/permutation name heuristic"
    if "marlin" in text:
        return "Marlin name heuristic"
    if "fmha" in text or "attention" in text:
        return "attention name heuristic"
    if "gemm" in text or "matmul" in text:
        return "GEMM name heuristic"
    return "other"


def summarize(gpu_events, runtime):
    kernels = [e for e in gpu_events if e["cat"] == "kernel"]
    copies = [e for e in gpu_events if e["cat"] == "gpu_memcpy"]
    groups = defaultdict(list)
    for event in kernels:
        args = event["args"]
        key = (event["name"], tuple(args.get("grid", [])), tuple(args.get("block", [])))
        groups[key].append(event)
    top = [{"name": key[0], "grid": key[1], "block": key[2], "launches": len(values),
            "family": family(key[0]), "summed_duration_us": sum(e["dur"] for e in values),
            "median_duration_us": statistics.median(e["dur"] for e in values)}
           for key, values in groups.items()]
    copied = defaultdict(list)
    for event in copies:
        copied[event["name"]].append(event)
    active = merged([interval(e) for e in gpu_events])
    gaps = [[a[1], b[0]] for a, b in zip(active, active[1:]) if b[0] > a[1]]
    delays = [e["ts"] - (runtime[e["args"]["correlation"]]["ts"] +
                         runtime[e["args"]["correlation"]]["dur"])
              for e in kernels if e["args"].get("correlation") in runtime]
    nccl = [e for e in kernels if family(e["name"]) == "NCCL"]
    large_gaps = []
    for start, stop in sorted(gaps, key=lambda x: x[1]-x[0], reverse=True)[:20]:
        overlaps = defaultdict(list)
        for api in runtime.values():
            begin, end = max(start, api["ts"]), min(stop, api["ts"] + api["dur"])
            if end > begin:
                overlaps[api["name"]].append((begin, end))
        large_gaps.append({"start_us": start, "stop_us": stop, "duration_us": stop-start,
            "overlapping_host_API_unions_us": {name: union_us(values) for name, values in overlaps.items()}})
    return {"kernel_count": len(kernels), "kernel_summed_duration_us": sum(e["dur"] for e in kernels),
            "kernel_union_us": union_us([interval(e) for e in kernels]),
            "all_recorded_GPU_activity_union_us": union_us([interval(e) for e in gpu_events]),
            "observed_GPU_extent_us": active[-1][1] - active[0][0] if active else None,
            "NCCL_kernel_count": len(nccl), "NCCL_kernel_union_us": union_us([interval(e) for e in nccl]),
            "top_kernel_geometry": sorted(top, key=lambda x: x["summed_duration_us"], reverse=True)[:30],
            "copies": {name: {"count": len(values), "copy_event_payload_bytes": sum(e["args"].get("bytes", 0) for e in values),
                       "union_us": union_us([interval(e) for e in values]),
                       "summed_duration_us": sum(e["dur"] for e in values)} for name, values in copied.items()},
            "recorded_GPU_activity_gaps": {"count": len(gaps), "sum_us": sum(b-a for a,b in gaps),
                       "largest": large_gaps},
            "GPU_start_minus_correlated_host_API_end_us": {"count": len(delays),
                       "median": statistics.median(delays) if delays else None,
                       "max": max(delays) if delays else None, "negative_count": sum(d < 0 for d in delays)}}


def readout(trace):
    phases = [e for e in events(trace) if e.get("ph") == "X" and e.get("cat") == "user_annotation"
              and e.get("name", "").startswith("SFT/")]
    if not phases:
        raise ValueError("Expected SFT phase annotations are missing")
    cpu, runtime, gpu, cpu_totals = {}, {}, [], defaultdict(lambda: [0, 0.])
    relevant = 0
    for event in events(trace):
        if event.get("ph") != "X" or "dur" not in event:
            continue
        category, args = event.get("cat"), event.get("args", {})
        if category not in {"cpu_op", "cuda_runtime", "cuda_driver", "kernel", "gpu_memcpy", "gpu_memset"}:
            continue
        relevant += 1
        if relevant > 2000000:
            raise ValueError("Bounded readout exceeded two million relevant events")
        if category == "cpu_op":
            phase = launch_phase(event, phases)
            if "External id" in args:
                cpu[args["External id"]] = phase
            cpu_totals[(phase, event["name"])][0] += 1
            cpu_totals[(phase, event["name"])][1] += event["dur"]
        elif category in {"cuda_runtime", "cuda_driver"}:
            if "correlation" in args:
                runtime[args["correlation"]] = {"ts": event["ts"], "dur": event["dur"],
                    "name": event["name"], "phase": launch_phase(event, phases),
                    "external_id": args.get("External id")}
        else:
            gpu.append({"ts": event["ts"], "dur": event["dur"], "name": event["name"], "cat": category,
                        "args": {k: args[k] for k in ["External id", "correlation", "device", "context", "stream", "bytes", "grid", "block"] if k in args}})
    devices, ownership = defaultdict(list), defaultdict(list)
    for event in gpu:
        args = event["args"]
        api = runtime.get(args.get("correlation"))
        phase = api["phase"] if api else cpu.get(args.get("External id"), "unattributed")
        method = "correlated host API launch" if api else "external CPU operation start" if phase != "unattributed" else "unattributed"
        event.update(launch_owned_phase=phase, attribution_method=method)
        devices[args.get("device", "unknown")].append(event)
        ownership[(args.get("device", "unknown"), phase)].append(event)
    phase_reports = []
    for (device, phase), values in ownership.items():
        annotations = [e for e in phases if e["name"] == phase]
        host_end = max((e["ts"] + e["dur"] for e in annotations), default=None)
        phase_reports.append({"device": device, "launch_owned_phase": phase,
            "attribution_methods": dict(Counter(e["attribution_method"] for e in values)),
            "last_GPU_end_after_host_annotation_us": max(0., max(e["ts"]+e["dur"] for e in values)-host_end) if host_end else None,
            **summarize(values, runtime)})
    launches = sorted(e["ts"] for e in runtime.values() if "launch" in e["name"].lower())
    return {"host_annotations": phases, "per_observed_device": {str(k): summarize(v, runtime) for k,v in devices.items()},
            "launch_owned_phases": phase_reports,
            "top_nested_CPU_operation_sums": [{"launch_owned_phase": k[0], "name": k[1], "count": v[0], "summed_duration_us": v[1]}
                for k,v in sorted(cpu_totals.items(), key=lambda x: x[1][1], reverse=True)[:40]],
            "host_kernel_launch_start_spacing_us": {"count": max(0,len(launches)-1),
                "largest": sorted([b-a for a,b in zip(launches,launches[1:])], reverse=True)[:20]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Nested worker directory")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result_path, trace = args.run / "result.json", args.run / f"rank{args.rank}.trace.json"
    receipt_path = args.run.parent / "receipt.json"
    result, receipt = json.loads(result_path.read_text()), json.loads(receipt_path.read_text())
    if receipt.get("exit_code") != 0 or receipt.get("timed_out") or result.get("model") != "31b" or not result.get("diagnostic_timing"):
        raise ValueError("Require a completed diagnostic 31B SFT run")
    report = {"schema": "larger_sft_selected_rank_trace_readout_v1", "physical_rank": args.rank,
        "selected_UUID": result["uuids"][args.rank], "profiled_repetition": result["profiled_repetition"],
        "evidence": [digest(p) for p in [result_path, receipt_path, trace, Path(__file__)]],
        "selected_rank_phase_timer_rows": result["per_rank"][args.rank]["rows"], **readout(trace),
        "limitations": ["Chrome timestamps/durations are microseconds; diagnostic profiler overhead is included.",
            "Host annotation end can precede GPU completion; ownership follows host API correlation or CPU operation, never GPU timestamp overlap.",
            "Launch attribution by same-process annotation time does not prove causality for background work. Unattributed events remain visible.",
            "Per-device kernel unions avoid double counting overlap. NCCL kernels can overlap compute and include waiting; their duration is not wire transfer time or payload bandwidth.",
            "Copy bytes are recorded memcpy payload, not PCIe physical traffic or all DRAM bytes. Pageable host API time can include synchronization and staging.",
            "Recorded activity gaps are absence of recorded GPU events on this rank/device, not hardware-idle or achieved occupancy measurements.",
            "Host launch spacing/launch-to-start delay includes asynchronous scheduling, waits and other streams; negative delay can mean GPU starts before API return.",
            "Nested CPU operation sums overlap and must not be added as exclusive CPU wall time.",
            "Profiler covers forward/backward; clip, optimizer, setup and final sync are outside trace context. No full-update or all-six bandwidth/quality claim."],
        "decision_checklist": ["Rank top kernels/geometry within launch-owned backward versus forward; preserve raw counts and overlap-safe unions.",
            "Test attention/FMHA, Marlin preparation/repack, dense BF16 GEMM and FSDP/NCCL hypotheses against actual critical spans.",
            "Inspect large gaps alongside CPU/runtime spans and copies before attributing launch, transfer or synchronization limits.",
            "Do not rerun historical activation-storage toggles. Reuse retained component evidence when geometry/contract matches.",
            "Choose one bounded component candidate with a measured material time budget; qualify numerical accuracy separately from exact hashes and training quality.",
            "Keep actual training DRAM GB/s null until complete actual-byte/coverage proof; profiled throughput never enters unprofiled speed curves."]}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
