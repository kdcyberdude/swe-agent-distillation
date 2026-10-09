"""Compare matched SFT inputs, useful work, gradient bytes and speed/energy."""
import argparse
import json
from pathlib import Path
import statistics


def compare(before, after):
    import torch
    from safetensors.torch import load_file
    a, b = [json.loads((p / "result.json").read_text()) for p in (before, after)]
    identity = ["workload", "model", "precision", "world_size", "inputs_sha256", "lora_rank", "lora_alpha", "model_config_sha256", "uuids", "measurement_scope"]
    if any(a[k] != b[k] for k in identity):
        raise ValueError("Comparison must use matching model, objective, precision, batch and GPU UUIDs")
    if not a["aggregate"] or len(a["aggregate"]) != len(b["aggregate"]):
        raise ValueError("Comparison must cover the same number of measured updates")
    if any(len(x["per_rank"]) != x["world_size"] for x in (a, b)):
        raise ValueError("Comparison has incomplete rank reports")
    changing = a.get("input_schedule_format") == "sft_varying_batches_v1"
    if changing or b.get("input_schedule_format"):
        if not changing or any(a.get(k) != b.get(k) for k in ("input_schedule_format", "input_helper_sha256")):
            raise ValueError("Changing-batch format and helper provenance must match")
        aggregate_keys = ("batch_index", "batch_sha256", "input_tokens", "target_tokens", "useful_model_training_flops_estimate")
        rank_keys = ("batch_index", "batch_sha256", "input_tokens", "target_tokens", "global_input_tokens", "global_target_tokens", "useful_model_training_flops_estimate")
        pairs = [(a["aggregate"], b["aggregate"], aggregate_keys)]
        pairs += [(x["rows"], y["rows"], rank_keys) for x, y in zip(a["per_rank"], b["per_rank"])]
        if any(len(x) != len(y) or any(k not in p or k not in q or p[k] != q[k]
                for p, q in zip(x, y) for k in keys) for x, y, keys in pairs):
            raise ValueError("Changing-batch comparisons must match every update's schedule, tokens and useful work")
    initial_hashes = [[r.get("initial_adapter_sha256") for r in result["per_rank"]] for result in (a, b)]
    initialization_verified = all(all(values) for values in initial_hashes)
    if initialization_verified and initial_hashes[0] != initial_hashes[1]:
        raise ValueError("Initial adapter bytes differ")
    gradient_work = []
    for rank in range(a["world_size"]):
        ga, gb = [load_file(str(p / f"rank{rank}.gradients.safetensors")) for p in (before, after)]
        if ga.keys() != gb.keys() or any(ga[k].shape != gb[k].shape for k in ga):
            raise ValueError("Adapter gradient layout changed")
        norm = sum(float(v.double().square().sum()) for v in ga.values())
        difference = sum(float((ga[k].double() - gb[k].double()).square().sum()) for k in ga)
        gradient_work.append({"rank": rank, "exact_gradient_bytes": all(torch.equal(ga[k].view(torch.uint8), gb[k].view(torch.uint8)) for k in ga),
                              "relative_l2_error": (difference / norm) ** .5 if norm else None})
    loss_error = max(abs(x["loss"] - y["loss"]) for x, y in zip(a["aggregate"], b["aggregate"]))
    speed_a, speed_b = [statistics.median(r["input_tokens_per_second"] for r in x["aggregate"]) for x in (a, b)]
    energy_a, energy_b = [statistics.median(r["joules"] for r in x["aggregate"]) for x in (a, b)]
    exact = loss_error == 0 and all(r["exact_gradient_bytes"] for r in gradient_work)
    bounded = loss_error <= .002 and all(r["relative_l2_error"] is not None and r["relative_l2_error"] <= .02 for r in gradient_work)
    trajectory = None
    if a.get("trajectory"):
        if any(len(rank["rows"]) != len(result["aggregate"]) + 1 for result in (a, b) for rank in result["per_rank"]):
            raise ValueError("Continuous comparison has incomplete per-update gradients")
        trajectory = {"all_update_gradient_bytes_exact": all(
            [r["gradient_sha256"] for r in x["rows"][1:]] == [r["gradient_sha256"] for r in y["rows"][1:]]
            for x, y in zip(a["per_rank"], b["per_rank"])), "final_adapter_and_optimizer_bytes_exact": True}
        for rank in range(a["world_size"]):
            states = [load_file(str(p / f"rank{rank}.training-state.safetensors")) for p in (before, after)]
            sa, sb = states
            trajectory["final_adapter_and_optimizer_bytes_exact"] &= sa.keys() == sb.keys() and all(
                sa[k].shape == sb[k].shape and sa[k].dtype == sb[k].dtype and
                torch.equal(sa[k].reshape(-1).view(torch.uint8), sb[k].reshape(-1).view(torch.uint8)) for k in sa)
        exact &= all(trajectory.values())
        bounded &= all(trajectory.values())  # No approximate continuous-state promotion gate is defined.
    loops = [x.get("measured_loop") for x in (a, b)]
    loop_comparison = None
    if all(loops):
        loop_comparison = {"input_tokens_per_second": [x["input_tokens_per_second"] for x in loops],
            "throughput_change_pct": 100 * (loops[1]["input_tokens_per_second"] / loops[0]["input_tokens_per_second"] - 1),
            "gpu_joules": [x["joules"] for x in loops],
            "energy_change_pct": 100 * (loops[1]["joules"] / loops[0]["joules"] - 1) if all(x["joules"] for x in loops) else None,
            "scope": loops[0]["scope"]}
    return {"baseline": str(before), "candidate": str(after), "inputs_sha256": a["inputs_sha256"],
            "quality_scope": ("changing-batch" if changing else "fixed input batch") + " loss and preclip adapter gradients" + (" across all updates, final adapters and AdamW state" if trajectory else "") + "; not validation accuracy or convergence",
            "matching_gpu_uuids": a["uuids"], "initial_adapter_bytes_verified": initialization_verified,
            "exact_loss_and_gradients": exact, "bf16_diagnostic_tolerance_pass": bounded,
            "trajectory": trajectory, "measured_loop": loop_comparison,
            "eligible_unprofiled_timing": not any(x.get("diagnostic_timing", False) for x in (a, b)),
            "tolerance": {"absolute_loss": .002, "gradient_relative_l2": .02}, "loss_absolute_error": loss_error,
            "per_gpu_gradients": gradient_work, "median_tokens_per_second": [speed_a, speed_b],
            "throughput_change_pct": 100 * (speed_b / speed_a - 1), "median_gpu_joules_per_step": [energy_a, energy_b],
            "energy_change_pct": 100 * (energy_b / energy_a - 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate)
    path = args.candidate / "comparison.json"
    with path.open("x") as file:
        file.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
