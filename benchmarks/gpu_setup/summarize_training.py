"""Report fixed-call training rates against the measured hardware reference."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(directory, hardware):
    result = json.loads((directory / "result.json").read_text())
    run = json.loads((directory / "run.json").read_text())
    receipt = run["receipt"]
    if receipt["exit_code"] != 0 or receipt["timed_out"]:
        raise ValueError("A successful terminal training receipt is required")
    reference = json.loads((hardware / "summary.json").read_text())
    rows = result["aggregate"]
    total_time = sum(row["worst_rank_step_seconds"] for row in rows)
    tokens = sum(rank["rows"][1]["tokens"] for rank in result["per_rank"])
    actions = sum(rank["rows"][1]["actions"] for rank in result["per_rank"])
    useful = rows[0]["useful_model_flops_estimate"]
    covered = rows[0]["covered_executed_matrix_flops"]
    calibrated_peak = reference["metrics"]["six_gpu/bf16_gemm/8192_8192_8192"]["median_rate"]
    nominal_peak = reference["nominal_dense_bf16_fp32_tflops"]["six_gpu"] * 1e12
    ranks = []
    phases = ["forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds", "step_seconds"]
    for rank in result["per_rank"]:
        timed = [row for row in rank["rows"] if not row["warmup"]]
        ranks.append({"rank": rank["rank"], "setup_seconds": rank["setup_seconds"],
                      "mean_seconds": {key: statistics.mean(row[key] for row in timed) for key in phases},
                      "peak_allocated_gib": max(row["peak_allocated_bytes"] for row in timed) / 2**30,
                      "arithmetic": rank["arithmetic"]})
    summary = {"scope": result["scope"], "training_run": str(directory), "hardware_reference": str(hardware),
               "repetitions": len(rows), "tokens_per_step": tokens, "actions_per_step": actions,
               "mean_six_gpu_step_seconds": total_time / len(rows),
               "six_gpu_tokens_per_second": len(rows) * tokens / total_time,
               "six_gpu_actions_per_second": len(rows) * actions / total_time,
               "useful_model_flops_estimate_per_step": useful,
               "executed_covered_matrix_flops_per_step": covered,
               "estimated_model_flop_utilization_pct_of_nominal_dense_bf16": 100 * len(rows) * useful / total_time / nominal_peak,
               "estimated_model_flop_utilization_pct_of_calibrated_bf16_gemm": 100 * len(rows) * useful / total_time / calibrated_peak,
               "covered_matrix_flop_utilization_pct_of_calibrated_bf16_gemm": 100 * len(rows) * covered / total_time / calibrated_peak,
               "training_dram_bandwidth_utilization": None,
               "training_dram_bandwidth_note": "NVML memory busy time is not bandwidth. Actual training DRAM traffic requires separate kernel counter profiling.",
               "per_rank": ranks, "complete_group_throughput_measured": False,
               "source_sha256": {"train.py": result["benchmark_source_sha256"], "flops.py": result["flops_source_sha256"]}}
    if "benchmark_configuration" in run:
        summary["benchmark_configuration"] = run["benchmark_configuration"]
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Fixed-call real-model training baseline", "", result["scope"].strip(), "",
             f"{len(rows)} uninstrumented repetitions after one instrumented warmup. "
             f"Each repetition processes {tokens:,} input tokens and {actions:,} actions across six ranks.", "",
             f"Mean step: **{summary['mean_six_gpu_step_seconds']:.3f} s**; "
             f"**{summary['six_gpu_tokens_per_second']:.2f} tokens/s**, "
             f"**{summary['six_gpu_actions_per_second']:.2f} actions/s**.", "",
             "| GPU | Forward + loss (s) | Backward + FSDP (s) | Check + clip (s) | AdamW (s) | Step (s) | Peak allocated GiB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for rank in ranks:
        seconds = rank["mean_seconds"]
        lines.append(f"| {rank['rank']} | " + " | ".join(f"{seconds[key]:.3f}" for key in phases)
                     + f" | {rank['peak_allocated_gib']:.2f} |")
    lines += ["", f"Estimated useful model arithmetic / nominal dense BF16 peak: **{summary['estimated_model_flop_utilization_pct_of_nominal_dense_bf16']:.2f}%**.",
              f"Estimated useful model arithmetic / measured six-GPU large BF16 GEMM rate: **{summary['estimated_model_flop_utilization_pct_of_calibrated_bf16_gemm']:.2f}%**.",
              f"Covered executed matrix arithmetic / measured GEMM rate: **{summary['covered_matrix_flop_utilization_pct_of_calibrated_bf16_gemm']:.2f}%**.", "",
              "These are BF16-equivalent arithmetic estimates for a W4 forward/BF16 frozen-input-VJP model. "
              "They are not hardware pipeline counters; covered executed work omits custom attention replay and padding. "
              "See result.json for observed operations and attention assumptions. Setup is excluded from step throughput.", "",
              summary["training_dram_bandwidth_note"], "",
              "Full CURRENT group throughput is reported separately by summarize_current.py. "
              "This fixed-call probe excludes that scope. Training bandwidth counters and driver comparisons are separate measurements.", ""]
    if "benchmark_configuration" in run:
        lines[4:4] = ["Configuration: NCCL_P2P_LEVEL=SYS, scoped to the benchmark processes. "
                      "Original numerical code and gates are retained.", ""]
    (directory / "summary.md").write_text("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    after = summarize(args.run.resolve(), args.hardware.resolve())
    if args.before:
        before = json.loads((args.before / "summary.json").read_text())
        if before["source_sha256"] != after["source_sha256"]:
            raise ValueError("Training benchmark sources differ; repeat matching sources")
        keys = ["mean_six_gpu_step_seconds", "six_gpu_tokens_per_second", "six_gpu_actions_per_second"]
        compared = {key: {"before": before[key], "after": after[key],
                          "change_pct": 100 * (after[key] / before[key] - 1)} for key in keys}
        (args.run / "comparison.json").write_text(json.dumps(compared, indent=2) + "\n")
    print(f"Wrote {args.run / 'summary.md'}")


if __name__ == "__main__":
    main()
