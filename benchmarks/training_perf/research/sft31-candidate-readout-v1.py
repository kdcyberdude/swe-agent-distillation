"""CPU-only numerical/cache readout; profiled reference timing is never a control."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
EXPECTED_ADAPTER = "3418ef64d07a3d9194c5b0879698d55828faebe91f561f591a45ec7975c03e21"
EXPECTED_WORKER = "d4242a1524f354f75bb3edb40f6fe91e8a7b9420046d98bf36e20ee6d9425b5f"
FIXTURE_SHA = "bbb2cbdba1263f1f64b5172f62d17a607340a3ba435914b7ad814026b2b54702"
TOLERANCE = {"absolute_loss": .002, "gradient_relative_l2": .02}


def evidence(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def tensor_error(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("Gradient representation differs")
    aa, bb = a.double(), b.double()
    if not torch.isfinite(aa).all() or not torch.isfinite(bb).all():
        raise ValueError("Nonfinite gradient")
    difference = aa - bb
    base_square, diff_square = float(aa.square().sum()), float(difference.square().sum())
    return {"elements": a.numel(), "baseline_square_sum": base_square,
            "difference_square_sum": diff_square,
            "relative_l2_error": math.sqrt(diff_square / base_square) if base_square else None,
            "max_abs_error": float(difference.abs().max()) if a.numel() else 0.,
            "error_RMS": math.sqrt(diff_square / a.numel()) if a.numel() else 0.,
            "exact_gradient_bytes": torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))}


def read_completed(worker):
    result = json.loads((worker / "result.json").read_text())
    receipt = json.loads((worker.parent / "receipt.json").read_text())
    job = json.loads((worker.parent / "job.json").read_text())
    if receipt.get("exit_code") != 0 or receipt.get("timed_out") or result["model"] != "31b":
        raise ValueError("Require completed 31B job")
    if result["world_size"] != 6 or result["trajectory"] or len(result["aggregate"]) != 1:
        raise ValueError("Require six-GPU one-update reset protocol")
    if result["inputs_sha256"] != FIXTURE_SHA:
        raise ValueError("Short fixture changed")
    if len(result["per_rank"]) != 6 or any(r["rank"] != i or len(r["rows"]) != 2 for i,r in enumerate(result["per_rank"])):
        raise ValueError("Incomplete rank/update coverage")
    for path, digest in job["source_sha256"].items():
        archived = worker.parent / "sources" / digest
        if evidence(archived)["sha256"] != digest:
            raise ValueError("Archived source digest mismatch")
    if job["source_sha256"].get(str(ROOT / "benchmarks/training_perf/sft.py")) != result["source_sha256"]:
        raise ValueError("Worker result does not match admitted source")
    return result, job


class WithoutPointerAccounting(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(isinstance(t, ast.Attribute) and t.attr == "pointer_av_calls" for t in node.targets):
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if ast.unparse(node.test) == "name == 'gpu_setup::pointer_av'":
            return None
        return self.generic_visit(node)

    def visit_Dict(self, node):
        pairs = [(k,v) for k,v in zip(node.keys,node.values) if not isinstance(k, ast.Constant) or k.value != "observed_pointer_av_calls"]
        node.keys, node.values = [k for k,v in pairs], [v for k,v in pairs]
        return self.generic_visit(node)


def readout(reference, candidate, historical):
    a, aj = read_completed(reference)
    b, bj = read_completed(candidate)
    if not a["diagnostic_timing"] or b["diagnostic_timing"] or b.get("native_prepared_cache") != "gpu_only":
        raise ValueError("Require diagnostic reference and unprofiled GPU-only candidate")
    for key in ("workload", "precision", "model_config_sha256", "checkpoint_header_sha256", "checkpoint_bytes",
                "inputs_sha256", "uuids", "lora_rank", "lora_alpha", "measurement_scope", "attention",
                "activation_storage", "checkpoint_cache", "softmax", "assignment", "example_order", "torch", "transformers"):
        if a[key] != b[key]:
            raise ValueError(f"Matched contract differs: {key}")
    adapter_path = str(ROOT / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py")
    worker_path = str(ROOT / "benchmarks/training_perf/sft.py")
    if bj["source_sha256"].get(adapter_path) != EXPECTED_ADAPTER or bj["source_sha256"].get(worker_path) != EXPECTED_WORKER:
        raise ValueError("Candidate cache/worker source was not the reviewed draft")
    source_differences = {p: [aj["source_sha256"].get(p), bj["source_sha256"].get(p)]
                          for p in set(aj["source_sha256"]) | set(bj["source_sha256"])
                          if aj["source_sha256"].get(p) != bj["source_sha256"].get(p)}
    source_classification = {}
    for p, values in source_differences.items():
        name = Path(p).name
        if p in (adapter_path, worker_path):
            source_classification[p] = "Reviewed cache toggle/worker admission and observation"
        elif name in ("fused_softmax.py", "window_attention.py"):
            worker_tree = ast.parse((candidate.parent / "sources" / b["source_sha256"]).read_text())
            if not any(isinstance(n, ast.If) and ast.unparse(n.test) == "args.softmax != 'torch'" and
                       any(isinstance(c, ast.ImportFrom) and c.module == "fused_softmax" for c in ast.walk(n)) for n in ast.walk(worker_tree)):
                raise ValueError("E2B softmax import guard changed")
            source_classification[p] = "E2B attention dependency inactive for31B softmax=torch"
        elif name == "gpu_queue.py":
            source_classification[p] = "Queue controller, not worker numerical code; profiled reference timing excluded"
        elif name == "flops.py":
            old_tree = ast.parse((reference.parent / "sources" / values[0]).read_text())
            new_tree = ast.parse((candidate.parent / "sources" / values[1]).read_text())
            if ast.dump(old_tree) != ast.dump(WithoutPointerAccounting().visit(new_tree)):
                raise ValueError("Other FLOPs observer behavior changed")
            if any(any(rank["arithmetic"].get("observed_pointer_av_calls", {}).values()) for rank in b["per_rank"]):
                raise ValueError("Pointer E2B operation observed in31B")
            source_classification[p] = "Only opaque E2B pointer operation accounting added; AST outside additions unchanged and calls zero"
        elif values[0] is None and Path(p).suffix in (".json", ".patch"):
            source_classification[p] = "Additional retained evidence/admission input, not runtime code"
        else:
            raise ValueError(f"Unclassified archived dependency changed: {p}")
    per_gpu, raw_evidence = [], []
    for rank, (ra, rb) in enumerate(zip(a["per_rank"], b["per_rank"])):
        if not ra["initial_adapter_sha256"] or ra["initial_adapter_sha256"] != rb["initial_adapter_sha256"] or ra["parameter_names"] != rb["parameter_names"]:
            raise ValueError("Initial adapters or parameter names differ")
        ar, br = ra["rows"][1], rb["rows"][1]
        if ar["input_tokens"] != br["input_tokens"] or ar["target_tokens"] != br["target_tokens"] or br["optimizer_step"] != 1:
            raise ValueError("First-update contract differs")
        for row in rb["rows"]:
            cache = row["native_prepared_cache_observation"]
            if cache["CPU_prepared_mirror_enabled"] or cache["no_CPU_mirror_device_index"] != rank:
                raise ValueError("Mirror/device admission failed")
            if any(cache[k] for k in ("CPU_prepared_bytes", "CPU_peak_prepared_bytes", "CPU_projection_entries")):
                raise ValueError("GPU-only mode retained prepared CPU cache")
            if cache["CPU_limit_bytes"] != 306561024 or cache["GPU_layer_limit_bytes"] != 306561024 or cache["GPU_peak_layer_bytes"] > 306561024:
                raise ValueError("Native layer cache bounds changed")
            if any(key != str(rank) for key in cache["GPU_active_layers"]):
                raise ValueError("Native GPU cache spans another device")
        files = [p / f"rank{rank}.gradients.safetensors" for p in (reference, candidate)]
        raw_evidence.extend(evidence(p) for p in files)
        hashes = [hashlib.sha256(), hashlib.sha256()]
        errors = []
        with safe_open(str(files[0]), framework="pt", device="cpu") as ga, safe_open(str(files[1]), framework="pt", device="cpu") as gb:
            if set(ga.keys()) != set(gb.keys()):
                raise ValueError("Gradient parameter keys differ")
            for key in sorted(ga.keys(), key=lambda k: int(k.removeprefix("parameter_"))):
                ta, tb = ga.get_tensor(key), gb.get_tensor(key)
                for h,t in zip(hashes, (ta,tb)):
                    h.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
                errors.append({"parameter": key, **tensor_error(ta,tb)})
        if any(h.hexdigest() != row["gradient_sha256"] for h,row in zip(hashes,(ar,br))):
            raise ValueError("Raw preclip gradient bytes do not match row digest")
        square, difference = sum(e["baseline_square_sum"] for e in errors), sum(e["difference_square_sum"] for e in errors)
        per_gpu.append({"physical_gpu": rank, "uuid": b["uuids"][rank], "initial_adapters_exact": True,
            "loss_absolute_error": abs(ar["global_loss_contribution"] - br["global_loss_contribution"]),
            "gradient_relative_l2_error": math.sqrt(difference / square) if square else None,
            "exact_gradient_bytes": all(e["exact_gradient_bytes"] for e in errors), "parameters": errors,
            "candidate_row": br, "candidate_warmup_cache": rb["rows"][0]["native_prepared_cache_observation"]})
    loss_error = abs(a["aggregate"][0]["loss"] - b["aggregate"][0]["loss"])
    report = {"schema": "sft31_no_cpu_mirror_readout_v1", "reference": str(reference.resolve()), "candidate": str(candidate.resolve()),
        "initial_adapters_exact_all_GPUs": True, "loss_absolute_error": loss_error,
        "existing_BF16_diagnostic_budget": TOLERANCE,
        "existing_BF16_diagnostic_budget_pass": loss_error <= TOLERANCE["absolute_loss"] and all(r["gradient_relative_l2_error"] is not None and r["gradient_relative_l2_error"] <= TOLERANCE["gradient_relative_l2"] for r in per_gpu),
        "per_gpu": per_gpu, "source_differences": source_differences, "source_classification": source_classification,
        "candidate_unprofiled_aggregate": b["aggregate"], "candidate_measured_loop": b["measured_loop"],
        "profiled_reference_timing_eligible": False,
        "quality": {"repeatability": "one candidate update", "higher_precision_accuracy": "unmeasured", "training_quality": "unmeasured"},
        "evidence": raw_evidence + [evidence(p / name) for p in (reference,candidate) for name in ("result.json",)] +
            [evidence(p.parent / name) for p in (reference,candidate) for name in ("job.json","receipt.json","launch.json")] + [evidence(Path(__file__))],
        "limitations": ["Profiled reference is only numerical; its timing/energy are excluded from speed comparison.",
            "Whole-model gradient L2 budget is retained diagnostic context, not higher-precision operation accuracy or training-quality proof.",
            "Hash differences are reported; no automatic arithmetic rejection from hash differences alone.",
            "Cache observations are cumulative snapshots including warmup, not raw PCIe/DRAM counter capture.",
            "Checkpoint header/size are pinned; full23GB checkpoint digest remains unavailable."]}
    h = json.loads((historical / "result.json").read_text())
    if not h.get("diagnostic_timing") and all(h[k] == b[k] for k in ("model", "inputs_sha256", "uuids", "precision", "measurement_scope")):
        speed = statistics.median(r["input_tokens_per_second"] for r in h["aggregate"])
        joules = statistics.median(r["joules"] for r in h["aggregate"])
        report["historical_screening_only"] = {"evidence": evidence(historical / "result.json"),
            "median_input_tokens_per_second": speed, "median_GPU_joules": joules,
            "candidate_throughput_change_pct": 100 * (b["aggregate"][0]["input_tokens_per_second"] / speed - 1),
            "candidate_energy_change_pct": 100 * (b["aggregate"][0]["joules"] / joules - 1),
            "caveat": "Historical source closure incomplete; single-run screening, not current matched unprofiled comparison."}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_initialized():
        raise ValueError("This reader must remain CPU-only")
    reference = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs/sft31_cpu_rank4_update1_profile_entry_v1_r1/worker"
    historical = ROOT / "benchmarks/results/training_perf/sft31_cpu_baseline_r3"
    report = readout(reference, args.candidate, historical)
    assert not torch.cuda.is_initialized()
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
