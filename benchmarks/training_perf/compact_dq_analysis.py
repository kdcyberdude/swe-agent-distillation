"""Reconcile halo64 dQ work and exact state gates for matched six-GPU SFT."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from compare import compare


ROOT = Path(__file__).resolve().parents[2]
ATTENTION_SOURCES = ("window_attention.py", "window_vjp.cu", "window_vjp.py",
                     "window_softmax.cu", "window_softmax.py", "softmax_backward.cu",
                     "softmax_backward.py", "fused_softmax.py")


def load(path):
    return json.loads(path.read_text())


def evidence(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    with path.open("x") as file:
        file.write(json.dumps(value, indent=2) + "\n")


def snapshot_sources(folder, names, sources):
    receipt = load(folder / "receipt.json")
    require(receipt["exit_code"] == 0 and not receipt["timed_out"], "Evidence run did not complete")
    for name in names:
        path = folder / "code" / name
        require(evidence(path)["sha256"] == receipt["source_sha256"][name], "Worker source snapshot changed")
        sources.append(path)
    return receipt


def component_gate(folder, candidate_receipt, sources):
    import torch
    from safetensors import safe_open

    component = load(folder / "attention-probe.json")
    receipt = snapshot_sources(folder, (*ATTENTION_SOURCES, "attention_probe.py"), sources)
    require(component["implementation"] == "window_dq_4090"
            and receipt["physical_indices"] in ([2], [3], [4]), "Expected a compact-dQ SM89 component")
    require(all(receipt["source_sha256"][name] == candidate_receipt["source_sha256"][name]
                for name in ATTENTION_SOURCES), "Component and full-model attention sources differ")
    cases = Path(receipt["command"][receipt["command"].index("--cases") + 1])
    if not cases.is_absolute():
        cases = ROOT / cases
    require({row["kind"] for row in component["results"]} == {"local", "global"}, "Incomplete component cases")
    for row in component["results"]:
        kind = row["kind"]
        case, metadata = cases / f"{kind}.safetensors", cases / f"{kind}.json"
        require(evidence(case)["sha256"] == row["case_sha256"] and load(metadata) == row["metadata"], "Captured case changed")
        require(row["capture_reference_check"]["exact"] and set(row["comparisons"]) == {"output", "query", "key", "value"}
                and all(value["exact"] and value["finite"] for value in row["comparisons"].values()), "Component reported byte gate failed")
        original = Path(row["metadata"]["source"])
        require(evidence(original)["sha256"] == row["metadata"]["source_sha256"], "Native attention source changed")
        reference, candidate = (folder / f"{kind}-{name}.safetensors" for name in ("reference", "candidate"))
        with safe_open(str(case), framework="pt", device="cpu") as captured, safe_open(str(reference), framework="pt", device="cpu") as a, safe_open(str(candidate), framework="pt", device="cpu") as b:
            require(set(a.keys()) == set(b.keys()) == {"output", "query", "key", "value"}, "Component array layout changed")
            require(torch.equal(captured.get_tensor("output").contiguous().view(torch.uint8),
                                a.get_tensor("output").contiguous().view(torch.uint8)), "Native component output differs from capture")
            for name in a.keys():
                left, right = a.get_tensor(name), b.get_tensor(name)
                require(left.shape == right.shape and left.dtype == right.dtype
                        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
                        and bool(torch.isfinite(right).all()), "Retained component arrays failed raw-byte or finite gate")
        sources += [case, metadata, original, reference, candidate]
    sources += [folder / name for name in ("attention-probe.json", "receipt.json", "launch.json")]
    return {"run": str(folder), "physical_indices": receipt["physical_indices"],
            "exact_outputs_and_qkv": True, "case_sha256": {r["kind"]: r["case_sha256"] for r in component["results"]}}


def analyze(run, components):
    import torch
    torch.set_num_threads(2)
    run = run.resolve()
    require(not (run / "window-analysis.json").exists() and not (run / "native-reference-comparison.json").exists(), "Derived reports already exist")
    result, primary = [load(run / name) for name in ("result.json", "comparison.json")]
    reference = Path(primary["baseline"])
    prior = load(reference / "result.json")
    sources = [folder / name for folder in (run, reference) for name in ("result.json", "receipt.json", "launch.json")]
    sources.append(run / "comparison.json")
    receipt = snapshot_sources(run, (*ATTENTION_SOURCES, "sft.py"), sources)
    snapshot_sources(reference, (*ATTENTION_SOURCES, "sft.py"), sources)
    require(result["model"] == "e2b" and result["softmax"] == "window_dq_4090"
            and prior["softmax"] == "window_av_4090", "Expected compact-dQ versus dense-dQ E2B configurations")
    require(all(x["trajectory"] and len(x["aggregate"]) == 12 and x["world_size"] == 6 for x in (prior, result))
            and receipt["physical_indices"] == list(range(6)), "Expected twelve continuous updates on GPUs0–5")
    require(result["checkpoint_cache"] == prior["checkpoint_cache"] == "mlp_window_capacity", "Cache policy changed")
    require(Path(primary["candidate"]).resolve() == run and primary == compare(reference, Path(primary["candidate"])), "Primary comparison no longer matches raw states")
    require(primary["exact_loss_and_gradients"] and primary["eligible_unprofiled_timing"]
            and primary["initial_adapter_bytes_verified"], "Exact unprofiled initialization/state gate failed")
    native_path = ROOT / "benchmarks/results/training_perf/e2b_six_eager_8k_trajectory_v1_r12"
    native = compare(native_path, run)
    require(native["exact_loss_and_gradients"] and native["eligible_unprofiled_timing"]
            and native["initial_adapter_bytes_verified"], "Initial-reference state gate failed")
    sources.append(native_path / "result.json")
    for folder in (run, reference, native_path):
        sources += [folder / f"rank{rank}.{kind}.safetensors" for rank in range(6) for kind in ("gradients", "training-state")]
    research_path = ROOT / "benchmarks/results/training_perf/e2b_contraction_clamped_halo_real7892_on_gpu2_v5/contraction-analysis.json"
    research = load(research_path)
    require(all(case["contractions"]["dQ"]["comparisons"]["raw_bytes_exact"] for case in research["cases"]), "Halo64 contraction gate failed")
    sources.append(research_path)
    for item in research["evidence"]:
        path = Path(item["path"])
        if not path.is_absolute():
            path = ROOT / path
        require(evidence(path)["sha256"] == item["sha256"], "Contraction evidence hash changed")
        sources.append(path)
    require(components, "Fresh integrated component gates are required")
    component_reports = [component_gate(folder.resolve(), receipt, sources) for folder in components]
    per_gpu = []
    phases = ("forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds", "final_sync_wait_seconds")
    for rank, (before, after) in enumerate(zip(prior["per_rank"], result["per_rank"])):
        require(before["rank"] == after["rank"] == rank and len(before["rows"]) == len(after["rows"]) == 13, "Rank reports changed order or length")
        require(before["checkpoint_cache"] == after["checkpoint_cache"], "Cache selections changed")
        require(all(a["input_tokens"] == b["input_tokens"] and a["checkpoint_cache_observation"] == b["checkpoint_cache_observation"]
                    for a, b in zip(before["rows"], after["rows"])), "Inputs or per-update cache work changed")
        tokens = after["rows"][0]["input_tokens"]
        require(all(row["input_tokens"] == tokens for row in after["rows"]), "Fixed rank input length changed")
        padded, width = ((tokens + 63) // 64) * 64, 640 + tokens % 64
        compact = rank in (2, 3, 4)
        expected = 28 * 2 * 8 * 256 * (tokens * tokens - padded * width) if compact else 0
        a, b = before["arithmetic"], after["arithmetic"]
        observed_phases = {p: a["observed_matrix_flops_by_phase"][p] - b["observed_matrix_flops_by_phase"][p] for p in ("forward", "backward")}
        observed = a["executed_covered_matrix_flops"] - b["executed_covered_matrix_flops"]
        require(observed == expected and observed_phases == {"forward": 0, "backward": expected}, f"GPU{rank} work changed outside the derived backward dQ product")
        require(a["useful_model_training_flops_estimate"] == b["useful_model_training_flops_estimate"], "Useful FLOPs changed")
        require(a["observed_aten_matrix_calls"] == b["observed_aten_matrix_calls"]
                and a["observed_native_group_gemm_calls"] == b["observed_native_group_gemm_calls"], "Matrix call counts changed")
        timed, control_timed = after["rows"][1:], before["rows"][1:]
        per_gpu.append({"rank": rank, "uuid": result["uuids"][rank], "tokens": tokens,
            "local_query_gradient": "packed_halo64" if compact else "dense",
            "covered_matrix_flops": b["executed_covered_matrix_flops"], "reference_covered_matrix_flops": a["executed_covered_matrix_flops"],
            "observed_matrix_flops_saved": observed, "derived_matrix_flops_saved": expected, "observed_matrix_flops_saved_by_phase": observed_phases,
            "local_dq_geometry": {"heads": 8, "head_dim": 256, "local_layers": 28, "dense_rows": tokens,
                "packed_rows": padded, "packed_width": width, "prefix_halo": 64, "origin": "max(0,64*b-576)"},
            "useful_model_flops_unchanged": True, "cache_unchanged": True,
            "cache_projection_count": sum(len(v) for v in after["checkpoint_cache"]["projections"].values()),
            "reference_peak_allocated_gib": max(r["peak_allocated_bytes"] for r in control_timed) / 1024**3,
            "peak_allocated_gib": max(r["peak_allocated_bytes"] for r in timed) / 1024**3,
            "peak_allocated_change_gib": (max(r["peak_allocated_bytes"] for r in timed) - max(r["peak_allocated_bytes"] for r in control_timed)) / 1024**3,
            "peak_reserved_gib": max(r["peak_reserved_bytes"] for r in timed) / 1024**3,
            "dense_score_gradient_payload_bytes_retained_per_local_vjp": 2 * 8 * tokens * tokens,
            "packed_score_gradient_payload_bytes_per_local_vjp": 2 * 8 * padded * width if compact else 0,
            "packed_key_payload_bytes_per_local_vjp": 2 * 8 * (padded // 64) * width * 256 if compact else 0,
            "median_phase_seconds": {p: statistics.median(r[p] for r in timed) for p in phases},
            "reference_median_phase_seconds": {p: statistics.median(r[p] for r in control_timed) for p in phases}})
    require(len(per_gpu) == 6, "Incomplete GPU reports")
    saved = sum(g["observed_matrix_flops_saved"] for g in per_gpu)
    report = {"status": "EXACT: 12-update fixed-batch diagnostic", "scope": primary["quality_scope"],
        "configuration": {k: result[k] for k in ("softmax", "checkpoint_cache")}, "trajectory": primary["trajectory"],
        "measured_loop_comparison": primary["measured_loop"], "native_reference_measured_loop_comparison": native["measured_loop"],
        "observed_matrix_flops_saved_per_update": saved,
        "covered_matrix_work_reduction_pct": 100 * saved / sum(g["reference_covered_matrix_flops"] for g in per_gpu),
        "work_derivation": "28 local layers × 2 × 8 heads × 256 channels × (N²−ceil(N/64)×64×(640+N%64)), backward dQ only on SM89 GPUs2/3/4; forward and matrix call counts unchanged. Observed ATen shapes include padding/replay, not hardware instruction counters.",
        "limits": "Finite-input halo64 dQ candidate: compact-dP outside-band zero signs are canonicalized; nonfinite propagation is unqualified. Dense BF16 score gradients remain for native Q.T@dS dK; native dV, GQA reshape/sum order, global attention and SM120 path remain. Fresh component byte gates and twelve exact fixed-batch updates do not establish universal identity, changing-context/convergence quality or absolute potential. Packed dS/K buffers add logical payload; their bytes are not physical DRAM transactions. Loop averages include inter-update checks and exclude setup/warmup/export; energy is GPU board energy only.",
        "component_gates": component_reports, "per_gpu": per_gpu}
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
    report["evidence"] = [evidence(path) for path in dict.fromkeys(sources)]
    write(run / "window-analysis.json", report)
    return {"run": str(run), "matrix_flops_saved_per_update": saved,
            "native_reference": native["measured_loop"], "primary_comparison": primary["measured_loop"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--component", type=Path, action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.component), indent=2))
