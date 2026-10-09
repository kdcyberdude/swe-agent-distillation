"""Completed unprofiled mirror/GPU-only pair, with separate profiler diagnostics."""
import argparse
import hashlib
from importlib.machinery import SourceFileLoader
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

reader = SourceFileLoader("candidate_reader", str(Path(__file__).with_name("sft31-candidate-readout-v1.py"))).load_module()
ROOT = reader.ROOT


def gradient_pair(a_path, b_path, names):
    errors = []
    digests = [hashlib.sha256(), hashlib.sha256()]
    with safe_open(str(a_path), framework="pt", device="cpu") as a, safe_open(str(b_path), framework="pt", device="cpu") as b:
        if set(a.keys()) != set(b.keys()):
            raise ValueError("Gradient keys changed")
        for key in sorted(a.keys(), key=lambda k: int(k.removeprefix("parameter_"))):
            tensors = [a.get_tensor(key), b.get_tensor(key)]
            for digest, tensor in zip(digests, tensors):
                digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            errors.append({"parameter": key, "name": names[int(key.removeprefix("parameter_"))],
                           **reader.tensor_error(*tensors)})
    norm, difference = sum(e["baseline_square_sum"] for e in errors), sum(e["difference_square_sum"] for e in errors)
    return {"relative_l2_error": math.sqrt(difference / norm) if norm else None,
            "exact_gradient_bytes": all(e["exact_gradient_bytes"] for e in errors),
            "raw_gradient_sha256": [h.hexdigest() for h in digests], "parameters": errors}


def analyze(control, candidate):
    a, aj = reader.read_completed(control)
    b, bj = reader.read_completed(candidate)
    if a["diagnostic_timing"] or b["diagnostic_timing"] or a.get("native_prepared_cache") != "mirror" or b.get("native_prepared_cache") != "gpu_only":
        raise ValueError("Require unprofiled original mirror and GPU-only modes")
    for key in ("workload", "precision", "model_config_sha256", "checkpoint_header_sha256", "checkpoint_bytes", "inputs_sha256", "uuids",
                "lora_rank", "lora_alpha", "measurement_scope", "attention", "activation_storage", "checkpoint_cache", "softmax",
                "assignment", "example_order", "torch", "transformers", "source_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Matched pair contract differs: {key}")
    runtime_sources = {p: h for p,h in bj["source_sha256"].items() if Path(p).suffix == ".py"}
    if runtime_sources.get(str(ROOT / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py")) != reader.EXPECTED_ADAPTER or b["source_sha256"] != reader.EXPECTED_WORKER:
        raise ValueError("Matched worker/cache source does not match reviewed pins")
    if any(aj["source_sha256"].get(p) != h for p,h in runtime_sources.items()):
        raise ValueError("Archived Python sources differ between unprofiled runs")
    reference = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs/sft31_cpu_rank4_update1_profile_entry_v1_r1/worker"
    profile, _ = reader.read_completed(reference)
    per_gpu, evidence = [], []
    for rank, (ra, rb) in enumerate(zip(a["per_rank"], b["per_rank"])):
        if ra["initial_adapter_sha256"] != rb["initial_adapter_sha256"] or ra["parameter_names"] != rb["parameter_names"]:
            raise ValueError("Initial adapters/parameter order differ")
        for r in ra["rows"]:
            cache = r["native_prepared_cache_observation"]
            if not cache["CPU_prepared_mirror_enabled"] or cache["no_CPU_mirror_device_index"] is not None:
                raise ValueError("Mirror control opt-in state differs")
            if cache["CPU_peak_prepared_bytes"] > 306561024 or cache["GPU_peak_layer_bytes"] > 306561024:
                raise ValueError("Control layer cache bound exceeded")
        for r in rb["rows"]:
            cache = r["native_prepared_cache_observation"]
            if cache["CPU_prepared_mirror_enabled"] or cache["no_CPU_mirror_device_index"] != rank or any(cache[k] for k in ("CPU_prepared_bytes","CPU_peak_prepared_bytes","CPU_projection_entries")):
                raise ValueError("GPU-only cache admission failed")
        paths = [p / f"rank{rank}.gradients.safetensors" for p in (control,candidate,reference)]
        evidence.extend(reader.evidence(p) for p in paths)
        paired = gradient_pair(paths[0], paths[1], ra["parameter_names"])
        profiler = gradient_pair(paths[2], paths[0], ra["parameter_names"])
        if paired["raw_gradient_sha256"] != [ra["rows"][1]["gradient_sha256"], rb["rows"][1]["gradient_sha256"]] or profiler["raw_gradient_sha256"][0] != profile["per_rank"][rank]["rows"][1]["gradient_sha256"]:
            raise ValueError("Raw gradient bytes do not match measured rows")
        per_gpu.append({"physical_gpu": rank, "uuid": b["uuids"][rank], "paired_gradients": paired,
            "profiled_reference_vs_unprofiled_mirror_gradients": profiler,
            "paired_loss_absolute_error": abs(ra["rows"][1]["global_loss_contribution"]-rb["rows"][1]["global_loss_contribution"]),
            "mirror_row": ra["rows"][1], "gpu_only_row": rb["rows"][1]})
    aa, bb = a["aggregate"][0], b["aggregate"][0]
    loss_error = abs(aa["loss"] - bb["loss"])
    loops = [x["measured_loop"] for x in (a,b)]
    return {"schema": "sft31_matched_cache_readout_v1", "control": str(control.resolve()), "candidate": str(candidate.resolve()),
        "eligible_unprofiled_timing": True, "paired_loss_absolute_error": loss_error,
        "existing_BF16_diagnostic_budget": reader.TOLERANCE,
        "existing_BF16_diagnostic_budget_pass": loss_error <= reader.TOLERANCE["absolute_loss"] and
            all(r["paired_gradients"]["relative_l2_error"] is not None and r["paired_gradients"]["relative_l2_error"] <= reader.TOLERANCE["gradient_relative_l2"] for r in per_gpu),
        "first_update": {"input_tokens_per_second": [aa["input_tokens_per_second"],bb["input_tokens_per_second"]],
            "step_seconds": [aa["step_seconds"],bb["step_seconds"]], "GPU_joules": [aa["joules"],bb["joules"]],
            "throughput_change_pct": 100*(bb["input_tokens_per_second"] / aa["input_tokens_per_second"]-1),
            "energy_change_pct": 100*(bb["joules"] / aa["joules"]-1)},
        "measured_loops": {"rows": loops, "throughput_change_pct": 100*(loops[1]["input_tokens_per_second"] / loops[0]["input_tokens_per_second"]-1),
            "energy_change_pct": 100*(loops[1]["joules"] / loops[0]["joules"]-1)},
        "per_gpu": per_gpu, "runtime_source_sha256": runtime_sources,
        "evidence": evidence + [reader.evidence(p/name) for p in (control,candidate,reference) for name in ("result.json",)] +
            [reader.evidence(p.parent/name) for p in (control,candidate,reference) for name in ("job.json","receipt.json","launch.json")] +
            [reader.evidence(Path(__file__)),reader.evidence(Path(reader.__file__))],
        "qualification": {"repeatability": "one matched unprofiled pair", "higher_precision_accuracy": "unmeasured", "training_quality": "unmeasured"},
        "actual_training_DRAM_GB_s": None,
        "limitations": ["Profiled reference comparison is only numerical, never included in speed/energy ratios.",
            "The common initial B=0 reset-update exercises zero LoRA A gradients; no later-step or quality qualification.",
            "Existing2% gradient budget is diagnostic context; hashes/L2 alone do not prove arithmetic error or quality change.",
            "Three runs can distinguish control variation but cannot prove a profiler-specific kernel/reduction cause.",
            "Prepared cache state proves mirror mode; eliminated bus bytes have no new raw candidate capture yet.",
            "Single matched pair is provisional performance evidence, not repeatability or training convergence."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not torch.cuda.is_initialized()
    report = analyze(args.control,args.candidate)
    assert not torch.cuda.is_initialized()
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
