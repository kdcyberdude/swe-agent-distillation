"""Attribute a selected E2B profile through CUDA-to-CPU operator correlations."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    args = parser.parse_args()
    analysis_source = args.run / "analysis-code" / Path(__file__).name
    analysis_source.parent.mkdir(exist_ok=True)
    with analysis_source.open("xb") as file:
        file.write(Path(__file__).read_bytes())
    trace = args.run / f"rank{args.rank}.trace.json"
    events = json.loads(trace.read_text())["traceEvents"]
    result = json.loads((args.run / "result.json").read_text())
    summary = next(r for r in json.loads((args.run / "profile-summary.json").read_text())
                   if Path(r["trace"]).name == trace.name)
    operators = {e["args"]["External id"]: e["name"] for e in events
                 if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    by_operator, bmm, rows = [defaultdict(lambda: [0, 0.]) for _ in range(3)]
    for event in events:
        if event.get("cat") != "kernel":
            continue
        name = event["name"]
        operator = operators.get(event.get("args", {}).get("External id"), "<no cpu_op>")
        by_operator[operator][0] += 1
        by_operator[operator][1] += event["dur"] / 1e6
        if operator == "aten::bmm":
            bmm[name][0] += 1
            bmm[name][1] += event["dur"] / 1e6
        if any(part in name for part in ("packed_forward(", "packed_vjp<", "fused_forward(", "fused_vjp<", "recompute_vjp(")):
            rows[name][0] += 1
            rows[name][1] += event["dur"] / 1e6
    report = {"scope": summary["scope"],
        "profiled_gpu": json.loads((args.run / "receipt.json").read_text())["physical_indices"][args.rank],
        "profiled_update": result.get("profiled_repetition", 0),
        "configuration": {k: result[k] for k in ("softmax", "checkpoint_cache", "assignment")},
        "selected_attention_bmm_summed_seconds": sum(value[1] for value in bmm.values()),
        "softmax_row_summed_seconds": sum(value[1] for value in rows.values()),
        "all_kernel_union_seconds": summary["kernel_union_seconds"],
        "bmm_kernels": [{"kernel": k, "launches": v[0], "summed_seconds": v[1]} for k, v in bmm.items()],
        "row_kernels": [{"kernel": k, "launches": v[0], "summed_seconds": v[1]} for k, v in rows.items()],
        "operator_kernel_sums": sorted([{"operator": k, "launches": v[0], "summed_seconds": v[1]}
            for k, v in by_operator.items()], key=lambda r: r["summed_seconds"], reverse=True),
        "limits": "CUDA External id maps kernels to CPU operators; aten::bmm identifies the attention products in this pinned E2B implementation. Summed kernel durations can overlap and include waiting. Different GPU/sequence profiles are not matched speed comparisons; the profiled measured run is excluded from performance points.",
        "next_target": ("Reduce the remaining dense dK/dV and global attention work and inspect elementwise mul/copy/fill traffic, preserving full-model numerical gates." if result["softmax"] == "window_dq_4090" else "Reduce the remaining dense dQ/dK/dV work and inspect global attention plus elementwise mul/copy/fill traffic, preserving full-model numerical gates." if result["softmax"] == "window_av_4090" else "Reduce the remaining dense attention AV/VJP work and inspect elementwise mul/copy/fill traffic and GEMM alignment on odd-length 4090 inputs, preserving full-model numerical gates."),
        "evidence": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in
            (trace, args.run / "profile-summary.json", args.run / "result.json", args.run / "receipt.json", analysis_source)]}
    with (args.run / "attention-bottleneck-analysis.json").open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("profiled_gpu", "selected_attention_bmm_summed_seconds",
        "softmax_row_summed_seconds", "all_kernel_union_seconds")}, indent=2))


if __name__ == "__main__":
    main()
