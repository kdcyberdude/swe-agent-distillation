"""Reconcile compact-dP work and exact state gates for matched six-GPU SFT."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from compare import compare


ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text())


def evidence(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    with path.open("x") as file:
        file.write(json.dumps(value, indent=2) + "\n")


def analyze(run):
    result, primary, receipt = [load(run / name) for name in ("result.json", "comparison.json", "receipt.json")]
    reference = Path(primary["baseline"])
    prior = load(reference / "result.json")
    require(receipt["exit_code"] == 0 and not receipt["timed_out"], "Candidate did not complete")
    require(result["model"] == "e2b" and result["softmax"] == "window_dp_4090"
            and prior["softmax"] == "window_vjp_4090", "Expected compact-dP versus dense-dP E2B configurations")
    require(result["trajectory"] and len(result["aggregate"]) == 12
            and receipt["physical_indices"] == list(range(6)), "Expected twelve continuous updates on GPUs0–5")
    require(result["checkpoint_cache"] == prior["checkpoint_cache"] == "mlp_window_capacity", "Cache policy changed")
    require(primary == compare(reference, run), "Primary comparison no longer matches the raw states")
    require(primary["exact_loss_and_gradients"] and primary["eligible_unprofiled_timing"], "Exact unprofiled gate failed")
    native_path = ROOT / "benchmarks/results/training_perf/e2b_six_eager_8k_trajectory_v1_r12"
    native = compare(native_path, run)
    require(native["exact_loss_and_gradients"] and native["eligible_unprofiled_timing"], "Initial-reference state gate failed")
    research_path = ROOT / "benchmarks/results/training_perf/research/compact-local-dp.json"
    research = load(research_path)
    sources = [run / name for name in ("result.json", "receipt.json", "launch.json", "comparison.json")]
    sources += [reference / "result.json", native_path / "result.json", research_path]
    for item in research["evidence"]:
        path = Path(item["path"])
        require(evidence(path)["sha256"] == item["sha256"], "Component evidence hash changed")
        sources.append(path)
    per_gpu = []
    for rank, (before, after) in enumerate(zip(prior["per_rank"], result["per_rank"])):
        require(before["rank"] == after["rank"] == rank, "Rank reports changed order")
        require(before["checkpoint_cache"] == after["checkpoint_cache"], "Cache selections or observations changed")
        require(all(a["input_tokens"] == b["input_tokens"] for a, b in zip(before["rows"], after["rows"])), "Rank inputs changed")
        require(all(a["checkpoint_cache_observation"] == b["checkpoint_cache_observation"]
                    for a, b in zip(before["rows"], after["rows"])), "Per-update cache work changed")
        tokens = after["rows"][0]["input_tokens"]
        padded = ((tokens + 63) // 64) * 64
        compact = rank in (2, 3, 4)
        dense_work = 2 * 8 * 256 * tokens * tokens
        compact_work = 2 * 8 * 256 * padded * 577
        expected = 28 * (dense_work - compact_work) if compact else 0
        a, b = before["arithmetic"], after["arithmetic"]
        observed = a["executed_covered_matrix_flops"] - b["executed_covered_matrix_flops"]
        require(observed == expected, f"GPU{rank} observed work does not equal padded compact-dP savings")
        require(a["observed_matrix_flops_by_phase"]["forward"] == b["observed_matrix_flops_by_phase"]["forward"]
                and a["observed_matrix_flops_by_phase"]["backward"] - b["observed_matrix_flops_by_phase"]["backward"] == expected,
                f"GPU{rank} work changed outside the expected backward products")
        require(a["useful_model_training_flops_estimate"] == b["useful_model_training_flops_estimate"], "Useful FLOPs changed")
        require(a["observed_aten_matrix_calls"] == b["observed_aten_matrix_calls"], "Matrix call counts changed")
        timed, control_timed = after["rows"][1:], before["rows"][1:]
        phases = ("forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds", "final_sync_wait_seconds")
        per_gpu.append({"rank": rank, "uuid": result["uuids"][rank], "tokens": tokens,
            "local_probability_gradient": "packed64x577" if compact else "dense",
            "covered_matrix_flops": b["executed_covered_matrix_flops"],
            "reference_covered_matrix_flops": a["executed_covered_matrix_flops"],
            "observed_matrix_flops_saved": observed, "derived_matrix_flops_saved": expected,
            "local_dp_geometry": {"heads": 8, "head_dim": 256, "local_layers": 28,
                "dense_rows": tokens, "packed_rows": padded, "packed_width": 577},
            "useful_model_flops_unchanged": True, "cache_unchanged": True,
            "cache_projection_count": sum(len(v) for v in after["checkpoint_cache"]["projections"].values()),
            "reference_peak_allocated_gib": max(r["peak_allocated_bytes"] for r in control_timed) / 1024**3,
            "peak_allocated_gib": max(r["peak_allocated_bytes"] for r in timed) / 1024**3,
            "peak_reserved_gib": max(r["peak_reserved_bytes"] for r in timed) / 1024**3,
            "logical_dp_output_bytes_saved_per_local_vjp": 2 * 8 * (tokens * tokens - padded * 577) if compact else 0,
            "median_phase_seconds": {name: statistics.median(r[name] for r in timed) for name in phases},
            "reference_median_phase_seconds": {name: statistics.median(r[name] for r in control_timed) for name in phases}})
    require(len(per_gpu) == result["world_size"] == 6, "Incomplete GPU reports")
    saved = sum(g["observed_matrix_flops_saved"] for g in per_gpu)
    old_work = sum(g["reference_covered_matrix_flops"] for g in per_gpu)
    report = {"status": "EXACT: 12-update fixed-batch diagnostic", "scope": primary["quality_scope"],
        "configuration": {k: result[k] for k in ("softmax", "checkpoint_cache")},
        "trajectory": primary["trajectory"], "measured_loop_comparison": primary["measured_loop"],
        "native_reference_measured_loop_comparison": native["measured_loop"],
        "observed_matrix_flops_saved_per_update": saved, "covered_matrix_work_reduction_pct": 100 * saved / old_work,
        "work_derivation": "28 local layers × 2 × 8 heads × 256 channels × (N² − ceil(N/64)×64×577), on SM89 GPUs2/3/4 only; observed warmup ATen matrix shapes include packed padding and replay, not hardware instruction counters.",
        "limits": "Finite-input candidate; nonfinite propagation is not qualified. Outside-band intermediate score-gradient zero signs are canonicalized, while complete fixed-batch adapter gradients and final states pass raw-byte gates. Dense AV/dQ/dK/dV, original operand order and GQA reduction remain. Logical tensor bytes are separate from physical DRAM transactions. These historical initial-reference and fresh matched-control measurements do not establish arbitrary-context identity, convergence quality or absolute potential.",
        "per_gpu": per_gpu}
    analysis_directory = run / "analysis-code"
    analysis_directory.mkdir(exist_ok=True)
    for path in (Path(__file__), Path(__file__).with_name("compare.py")):
        target = analysis_directory / path.name
        with target.open("xb") as file:
            file.write(path.read_bytes())
        sources.append(target)
    native_output = run / "native-reference-comparison.json"
    write(native_output, native)
    sources.append(native_output)
    report["evidence"] = [evidence(path) for path in sources]
    write(run / "window-analysis.json", report)
    return {"run": str(run), "matrix_flops_saved_per_update": saved,
            "native_reference": native["measured_loop"], "primary_comparison": primary["measured_loop"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(analyze(parser.parse_args().run), indent=2))
