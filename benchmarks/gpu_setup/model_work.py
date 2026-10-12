"""Derive full-group model arithmetic from matrix shapes and observed operations."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def estimate(observation):
    base = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
    config = json.loads((base / "config.json").read_text())["text_config"]
    # Read only the safetensors header; never materialize the checkpoint.
    with (base / "model.safetensors").open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header_bytes = stream.read(size)
    header = json.loads(header_bytes)
    weights = {}
    for name, tensor in header.items():
        if ".layers." in name and name.endswith(".weight_packed"):
            if tensor["dtype"] != "I32":
                raise ValueError("Expected the qualified INT32-packed W4 layout")
            n, packed_k = tensor["shape"]
            weights[name] = (n, 8 * packed_k)
    base_elements = sum(n * k for n, k in weights.values())
    lora_elements = sum(32 * (n + k) for name, (n, k) in weights.items()
                        if "q_proj" in name or "v_proj" in name)
    if len(weights) != 410 or lora_elements != 43827200:
        raise ValueError("Unexpected frozen projection or LoRA topology")
    # Frozen projections: forward + input VJP. Each LoRA product also has a
    # weight gradient. RoPE has two position-frequency outer products.
    per_token = 4 * base_elements + 6 * lora_elements + config["head_dim"] + config["global_head_dim"]
    per_action = 4 * config["hidden_size"] * config["vocab_size"]
    observed = json.loads(observation.read_text())
    witnesses = []
    for rank in observed["per_rank"]:
        row = rank["rows"][0]
        predicted = per_token * row["tokens"] + per_action * row["actions"]
        actual = rank["arithmetic"]["useful_projection_head_lora_forward_and_vjp_flops"]
        if predicted != actual:
            raise ValueError(f"Matrix shape accounting disagrees with observed rank {rank['rank']}")
        witnesses.append({"rank": rank["rank"], "observed_matrix_flops": actual, "shape_accounting_exact": True})
    rollouts = ROOT / "grpo_workstation_lab/experiments/FRESHHEADPP1THREEFASTAPI5ITER5/prepared_rollouts.json"
    group = json.loads(rollouts.read_text())
    tokens = actions = attention = first_k_boundary = 0
    lengths = []
    for rollout in group:
        for segment in rollout["segments"]:
            length = len(segment["input_ids"])
            lengths.append(length)
            tokens += length
            actions += sum(segment["action_mask"])
            for index, kind in enumerate(config["layer_types"]):
                local = kind == "sliding_attention"
                window = min(length, config["sliding_window"]) if local else length
                pairs = window * (window + 1) // 2 + max(0, length - window) * window
                dim = config["head_dim"] if local else config["global_head_dim"]
                attention += 12 * config["num_attention_heads"] * dim * pairs
                if index == 0:
                    first_k_boundary += 2 * config["num_attention_heads"] * dim * pairs
    return {"tokens": tokens, "actions": actions, "calls": len(lengths), "maximum_tokens": max(lengths),
            "frozen_projection_elements": base_elements, "lora_elements": lora_elements,
            "per_token_observed_graph_matrix_flops": per_token,
            "per_action_selected_head_flops": per_action,
            "projection_lora_head_position_flops": per_token * tokens + per_action * actions,
            "attention_algorithmic_flops_estimate": attention,
            "model_training_flops_estimate": per_token * tokens + per_action * actions + attention,
            "first_layer_attention_k_gradient_boundary_uncertainty_flops": first_k_boundary,
            "six_observed_shape_witnesses": witnesses,
            "observation": str(observation), "observation_sha256": hashlib.sha256(observation.read_bytes()).hexdigest(),
            "checkpoint_header_sha256": hashlib.sha256(header_bytes).hexdigest(),
            "config_sha256": hashlib.sha256((base / "config.json").read_bytes()).hexdigest(),
            "rollouts_sha256": hashlib.sha256(rollouts.read_bytes()).hexdigest(),
            "assumptions": [
                "One FMA is two FLOPs; matrix counts are BF16-equivalent for W4 forward/BF16 input VJP",
                "All projection input VJPs and both LoRA operand gradients match the six observed first-call graphs",
                "Full CURRENT retains the qualified original forward and derivative arithmetic",
                "Exact causal/window pair geometry; QK/AV and Q/K/V derivatives; no tile-padding FLOPs",
                "First-layer K-gradient boundary is shown as an uncertainty, separate from projection observations",
                "Useful graph work excludes checkpoint replay, softmax, norms, nonlinearities, optimizer and reductions",
                "No hardware instruction or memory-traffic counter is inferred from these estimates"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = estimate(args.observation.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Full group: {result['model_training_flops_estimate'] / 1e15:.3f} PFLOPs estimated useful graph arithmetic; six observed matrix witnesses agree exactly")


if __name__ == "__main__":
    main()
