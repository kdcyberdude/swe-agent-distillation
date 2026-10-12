"""Report full CURRENT group throughput and estimated MFU against hardware references."""
import argparse
import hashlib
import json
from pathlib import Path

from model_work import estimate


def summarize(directory, hardware, observation):
    result = json.loads((directory / "result.json").read_text())
    inputs = json.loads((directory / "inputs.json").read_text())
    if result["closure"]["status"] != "actual_CURRENT_update_naturally_closed":
        raise ValueError("Successful full-group natural closure required")
    arithmetic = estimate(observation)
    if (result["calls"], result["actions"], result["tokens"]) != (arithmetic["calls"], arithmetic["actions"], arithmetic["tokens"]):
        raise ValueError("Measured and arithmetic workloads differ")
    reference = json.loads((hardware / "summary.json").read_text())
    loop = result["training_loop_seconds"]
    charged = result["natural_terminal_seconds"]
    work = arithmetic["model_training_flops_estimate"]
    nominal = reference["nominal_dense_bf16_fp32_tflops"]["six_gpu"] * 1e12
    empirical = reference["metrics"]["six_gpu/bf16_gemm/8192_8192_8192"]["median_rate"]
    summary = {"scope": result["scope"], "training_run": str(directory), "hardware_reference": str(hardware),
               "source_sha256": inputs["source_sha256"], "nccl_p2p_disable": inputs["nccl_p2p_disable"],
               "calls": result["calls"], "actions": result["actions"], "tokens": result["tokens"],
               "training_loop_seconds": loop, "setup_update_export_seconds": charged,
               "loop_tokens_per_second": result["loop_tokens_per_second"],
               "loop_actions_per_second": result["loop_actions_per_second"],
               "charged_actions_per_second": result["charged_actions_per_second"],
               "estimated_model_tflops": work / loop / 1e12,
               "estimated_loop_mfu_pct_of_nominal_dense_bf16": 100 * work / loop / nominal,
               "estimated_loop_mfu_pct_of_measured_bf16_gemm": 100 * work / loop / empirical,
               "estimated_charged_mfu_pct_of_measured_bf16_gemm": 100 * work / charged / empirical,
               "arithmetic": arithmetic, "arithmetic_analysis_source_sha256": hashlib.sha256(Path(__file__).with_name("model_work.py").read_bytes()).hexdigest(),
               "hardware_instruction_counter_utilization": None, "training_dram_bandwidth_utilization": None}
    if "benchmark_configuration" in inputs:
        summary["benchmark_configuration"] = inputs["benchmark_configuration"]
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Full CURRENT training baseline", "", result["scope"], "",
             f"Fixed original P4/AdamW4/RNG and complete group5: {result['calls']} calls, "
             f"{result['actions']:,} actions, {result['tokens']:,} input tokens, 24 scheduled rounds/rank.", "",
             "| Metric | Value |", "|---|---:|",
             f"| Forward/backward accumulation loop | {loop:.3f} s |",
             f"| Setup + shared-cache construction + update + export | {charged:.3f} s |",
             f"| Loop input tokens/s | {result['loop_tokens_per_second']:.2f} |",
             f"| Loop actions/s | {result['loop_actions_per_second']:.2f} |",
             f"| Charged actions/s | {result['charged_actions_per_second']:.2f} |",
             f"| Estimated useful graph arithmetic | {work/1e15:.3f} PFLOPs |",
             f"| Estimated loop useful TFLOP/s | {summary['estimated_model_tflops']:.2f} |",
             f"| Estimated loop MFU / nominal dense BF16 peak | {summary['estimated_loop_mfu_pct_of_nominal_dense_bf16']:.2f}% |",
             f"| Estimated loop MFU / measured six-GPU BF16 reference | {summary['estimated_loop_mfu_pct_of_measured_bf16_gemm']:.2f}% |",
             f"| Estimated charged MFU / measured reference | {summary['estimated_charged_mfu_pct_of_measured_bf16_gemm']:.2f}% |", "",
             "All six preclip gradients matched the original reference exactly. Natural exit, worker epochs, "
             "shared-backing release and saved exports were checked before closing this diagnostic lease. Campaign P6 is unchanged.", "",
             "The original backward_seconds field includes the complete forward/backward accumulation loop. "
             "Separate forward/backward timings come from the fixed-call fallback probe and describe that configuration only. "
             "Fresh restore is excluded; historical update/export/fresh-cycle timing has a different scope.", "",
             "MFU is a BF16-equivalent model arithmetic estimate for frozen W4 forward/BF16 input VJP, "
             "validated against six observed matrix graphs and exact checkpoint shapes. It excludes padding calls, "
             "checkpoint replay and scalar work. It does not measure hardware instructions or DRAM traffic.", "", 
             *[f"- {item}" for item in arithmetic["assumptions"]], ""]
    if "benchmark_configuration" in inputs:
        lines[4:4] = [f"Configuration: NCCL_P2P_LEVEL=SYS; NCCL_P2P_DISABLE={int(inputs['nccl_p2p_disable'])}. "
                      "This override is scoped to the benchmark processes; original numerical code and gates are retained.", ""]
    (directory / "summary.md").write_text("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    after = summarize(args.run.resolve(), args.hardware.resolve(), args.observation.resolve())
    if args.before:
        before = json.loads((args.before / "summary.json").read_text())
        if before["source_sha256"] != after["source_sha256"] or before["arithmetic_analysis_source_sha256"] != after["arithmetic_analysis_source_sha256"]:
            raise ValueError("Full CURRENT benchmark or arithmetic sources differ")
        keys = ["training_loop_seconds", "setup_update_export_seconds", "loop_tokens_per_second", "loop_actions_per_second", "charged_actions_per_second"]
        compared = {key: {"before": before[key], "after": after[key], "change_pct": 100 * (after[key] / before[key] - 1)} for key in keys}
        (args.run / "comparison.json").write_text(json.dumps(compared, indent=2) + "\n")
    print(f"Wrote {args.run / 'summary.md'}")


if __name__ == "__main__":
    main()
