"""Streaming, CPU-only memcpy payload and nested CPU origin diagnostic."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from importlib.machinery import SourceFileLoader

reader = SourceFileLoader("trace_readout", str(Path(__file__).with_name("larger-sft-trace-readout-v1.py"))).load_module()


def analyze(trace):
    cpu, runtime, copies, phases = [], {}, [], []
    for e in reader.events(trace):
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat, args = e.get("cat"), e.get("args", {})
        if cat == "user_annotation" and e["name"].startswith("SFT/"):
            phases.append(e)
        elif cat == "cpu_op":
            cpu.append({k: e[k] for k in ("name", "ts", "dur", "pid", "tid")})
            cpu[-1]["id"] = args.get("External id")
        elif cat in ("cuda_runtime", "cuda_driver") and "correlation" in args:
            runtime[args["correlation"]] = {k: e[k] for k in ("name", "ts", "dur", "pid", "tid")}
            runtime[args["correlation"]]["id"] = args.get("External id")
        elif cat == "gpu_memcpy":
            copies.append({"name": e["name"], "ts": e["ts"], "dur": e["dur"], "args": args})
        if len(cpu) + len(runtime) + len(copies) > 2000000:
            raise ValueError("Bounded analysis exceeded two million relevant events")
    # Infer containment on the same host thread, not a Python call stack.
    stacks, by_id = defaultdict(list), {}
    for e in sorted(cpu, key=lambda v: (v["pid"], v["tid"], v["ts"], -v["dur"])):
        stack = stacks[(e["pid"], e["tid"])]
        while stack and (stack[-1]["ts"] + stack[-1]["dur"] < e["ts"] + e["dur"] or stack[-1]["ts"] + stack[-1]["dur"] <= e["ts"]):
            stack.pop()
        e["parent"] = stack[-1]["id"] if stack else None
        if e["id"] is not None:
            by_id[e["id"]] = e
        stack.append(e)
    def chain(key):
        result, seen = [], set()
        while key in by_id and key not in seen:
            seen.add(key)
            e = by_id[key]
            result.append(e["name"])
            key = e["parent"]
        return list(reversed(result))
    origins, sizes = defaultdict(list), defaultdict(list)
    api_groups = defaultdict(list)
    for e in copies:
        api = runtime.get(e["args"].get("correlation"))
        source = chain(api["id"] if api else e["args"].get("External id"))
        phase = reader.launch_phase(api, phases) if api else "unattributed"
        origins[(phase, e["name"], tuple(source))].append(e)
        sizes[(phase, e["name"], e["args"].get("bytes", 0))].append(e)
        if api:
            api_groups[(phase, e["name"], api["name"])].append(api)
    def totals(es):
        return {"count": len(es), "payload_bytes": sum(e["args"].get("bytes", 0) for e in es),
                "summed_copy_duration_us": sum(e["dur"] for e in es),
                "copy_union_us": reader.union_us([reader.interval(e) for e in es])}
    return {"cpu_operation_count": len(cpu), "memcpy_count": len(copies),
            "origin_groups": sorted([{"phase": k[0], "copy_kind": k[1], "nested_CPU_names": k[2], **totals(v)} for k,v in origins.items()], key=lambda e: e["summed_copy_duration_us"], reverse=True),
            "payload_size_histogram": sorted([{"phase": k[0], "copy_kind": k[1], "bytes_per_copy": k[2], **totals(v)} for k,v in sizes.items()], key=lambda e: e["payload_bytes"], reverse=True),
            "correlated_host_copy_APIs": [{"phase": k[0], "copy_kind": k[1], "host_API": k[2], "count": len(v),
                "host_API_summed_duration_us": sum(e["dur"] for e in v),
                "host_API_union_us": reader.union_us([reader.interval(e) for e in v])} for k,v in api_groups.items()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads((args.run.parent / "receipt.json").read_text())
    result = json.loads((args.run / "result.json").read_text())
    if receipt.get("exit_code") != 0 or receipt.get("timed_out") or result.get("model") != "31b" or not result.get("diagnostic_timing"):
        raise ValueError("Require a completed diagnostic 31B run")
    trace = args.run / "rank4.trace.json"
    report = {"schema": "larger_sft_copy_origins_v1", "physical_rank": 4, "selected_UUID": result["uuids"][4],
              "evidence": [reader.digest(p) for p in (trace, args.run / "result.json", args.run.parent / "receipt.json", Path(__file__), Path(reader.__file__))],
              **analyze(trace), "limitations": [
                  "CPU names are inferred same-thread nested event containment, not source line/Python stack capture.",
                  "CUDA API correlation determines phase and CPU operation; no temporal-overlap attribution of GPU work.",
                  "Copy durations and host API durations can overlap kernels/each other and do not add as exclusive step time.",
                  "Payload bytes are memcpy bytes, not physical PCIe traffic or GPU DRAM counters.",
                  "Profiler perturbation and one selected rank prevent unprofiled speed or six-GPU bandwidth claims."]}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
