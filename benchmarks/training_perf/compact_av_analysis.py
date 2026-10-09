"""Reconcile halo64 AV work and exact state gates for matched six-GPU SFT."""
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
    require(result["model"] == "e2b" and result["softmax"] == "window_av_4090"
            and prior["softmax"] == "window_dp_4090", "Expected packed-AV versus dense-AV E2B configurations")
    require(result["trajectory"] and len(result["aggregate"]) == 12
            and receipt["physical_indices"] == list(range(6)), "Expected twelve continuous updates on GPUs0–5")
    require(result["checkpoint_cache"] == prior["checkpoint_cache"] == "mlp_window_capacity", "Cache policy changed")
    require(primary == compare(reference, run), "Primary comparison no longer matches raw states")
    require(primary["exact_loss_and_gradients"] and primary["eligible_unprofiled_timing"], "Exact unprofiled gate failed")
    native_path = ROOT / "benchmarks/results/training_perf/e2b_six_eager_8k_trajectory_v1_r12"
    native = compare(native_path, run)
    require(native["exact_loss_and_gradients"] and native["eligible_unprofiled_timing"], "Initial-reference state gate failed")
    research_path = ROOT / "benchmarks/results/training_perf/e2b_contraction_clamped_halo_real7892_on_gpu2_v5/contraction-analysis.json"
    research = load(research_path)
    sources = [run / name for name in ("result.json", "receipt.json", "launch.json", "comparison.json")]
    sources += [reference / "result.json", native_path / "result.json", research_path]
    for item in research["evidence"]:
        path = Path(item["path"])
        require(evidence(path)["sha256"] == item["sha256"], "Contraction evidence hash changed")
        sources.append(path)
    for label in ("e2b_attention_window_av_probe_gpu4_v1", "e2b_attention_window_av_probe_gpu2_v2"):
        folder = ROOT / "benchmarks/results/training_perf" / label
        component = load(folder / "attention-probe.json")
        require(component["implementation"] == "window_av_4090" and all(
            r["capture_reference_check"]["exact"] and all(c["exact"] for c in r["comparisons"].values())
            for r in component["results"]), "Complete attention component byte gate failed")
        sources += [folder / name for name in ("attention-probe.json", "receipt.json", "code/window_softmax.cu", "code/window_attention.py")]
    for name in ("window_softmax.cu", "window_attention.py", "fused_softmax.py", "sft.py"):
        path = run / "code" / name
        require(evidence(path)["sha256"] == receipt["source_sha256"][name], "Worker source snapshot changed")
        sources.append(path)
    per_gpu = []
    phases = ("forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds", "final_sync_wait_seconds")
    for rank, (before, after) in enumerate(zip(prior["per_rank"], result["per_rank"])):
        require(before["rank"] == after["rank"] == rank, "Rank reports changed order")
        require(before["checkpoint_cache"] == after["checkpoint_cache"], "Cache selections changed")
        require(all(a["input_tokens"] == b["input_tokens"] and
                    a["checkpoint_cache_observation"] == b["checkpoint_cache_observation"]
                    for a, b in zip(before["rows"], after["rows"])), "Rank inputs or per-update cache work changed")
        tokens = after["rows"][0]["input_tokens"]
        padded, width = ((tokens + 63) // 64) * 64, 640 + tokens % 64
        compact = rank in (2, 3, 4)
        expected_phase = 28 * 2 * 8 * 256 * (tokens * tokens - padded * width) if compact else 0
        a, b = before["arithmetic"], after["arithmetic"]
        observed_phases = {p: a["observed_matrix_flops_by_phase"][p] - b["observed_matrix_flops_by_phase"][p]
                           for p in ("forward", "backward")}
        require(all(v == expected_phase for v in observed_phases.values()), f"GPU{rank} forward/replay AV work does not match halo64 geometry")
        observed = a["executed_covered_matrix_flops"] - b["executed_covered_matrix_flops"]
        require(observed == 2 * expected_phase, f"GPU{rank} total covered work changed outside AV")
        require(a["useful_model_training_flops_estimate"] == b["useful_model_training_flops_estimate"], "Useful FLOPs changed")
        require(a["observed_aten_matrix_calls"] == b["observed_aten_matrix_calls"], "Matrix call counts changed")
        timed, control_timed = after["rows"][1:], before["rows"][1:]
        per_gpu.append({"rank": rank, "uuid": result["uuids"][rank], "tokens": tokens,
            "local_attention_output": "packed_halo64" if compact else "dense",
            "covered_matrix_flops": b["executed_covered_matrix_flops"], "reference_covered_matrix_flops": a["executed_covered_matrix_flops"],
            "observed_matrix_flops_saved": observed, "derived_matrix_flops_saved": 2 * expected_phase,
            "observed_matrix_flops_saved_by_phase": observed_phases,
            "local_av_geometry": {"heads": 8, "head_dim": 256, "local_layers": 28, "dense_rows": tokens,
                "packed_rows": padded, "packed_width": width, "prefix_halo": 64, "origin": "max(0,64*b-576)"},
            "useful_model_flops_unchanged": True, "cache_unchanged": True,
            "cache_projection_count": sum(len(v) for v in after["checkpoint_cache"]["projections"].values()),
            "reference_peak_allocated_gib": max(r["peak_allocated_bytes"] for r in control_timed) / 1024**3,
            "peak_allocated_gib": max(r["peak_allocated_bytes"] for r in timed) / 1024**3,
            "peak_reserved_gib": max(r["peak_reserved_bytes"] for r in timed) / 1024**3,
            "logical_av_buffer_bytes_saved_per_forward": 2 * 8 * (tokens * tokens - padded * width - (padded // 64) * width * 256) if compact else 0,
            "median_phase_seconds": {p: statistics.median(r[p] for r in timed) for p in phases},
            "reference_median_phase_seconds": {p: statistics.median(r[p] for r in control_timed) for p in phases}})
    require(len(per_gpu) == result["world_size"] == 6, "Incomplete GPU reports")
    saved = sum(g["observed_matrix_flops_saved"] for g in per_gpu)
    report = {"status": "EXACT: 12-update fixed-batch diagnostic", "scope": primary["quality_scope"],
        "configuration": {k: result[k] for k in ("softmax", "checkpoint_cache")},
        "trajectory": primary["trajectory"], "measured_loop_comparison": primary["measured_loop"],
        "native_reference_measured_loop_comparison": native["measured_loop"],
        "observed_matrix_flops_saved_per_update": saved,
        "covered_matrix_work_reduction_pct": 100 * saved / sum(g["reference_covered_matrix_flops"] for g in per_gpu),
        "work_derivation": "28 local layers × 2 × 8 heads × 256 channels × (N²−ceil(N/64)×64×(640+N%64)) in each observed forward and backward-replay phase on SM89 GPUs2/3/4. Observed ATen shapes include padding/replay, not hardware instruction counters.",
        "limits": "Halo64 AV preserves the reference BF16 probability boundary; the qualified compact-dP/full-index VJP and native dense dQ/dK/dV/GQA remain. Component reports and twelve exact updates cover fixed inputs, not universal identity, changing contexts, convergence quality or absolute potential. Logical tensor payloads are separate from actual DRAM transactions. Both fresh control and initial-reference loop measurements include inter-update checks, exclude setup/warmup/export, and use GPU board energy only.",
        "per_gpu": per_gpu}
    directory = run / "analysis-code"
    directory.mkdir(exist_ok=True)
    for path in (Path(__file__), Path(__file__).with_name("compare.py")):
        target = directory / path.name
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
