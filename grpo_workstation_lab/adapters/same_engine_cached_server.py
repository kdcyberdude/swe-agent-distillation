"""One frozen #5 first-action HTTP bridge using the resident Gemma4 hybrid cache.

The parent supplies an exclusive six-GPU lease and a pinned manifest. This
adapter only changes decoding; the existing one-call HTTP contract stays fixed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import same_engine_server as bridge
from same_engine_cache_probe import install_cache_forward, next_logprobs

LAB = bridge.LAB
MANIFEST = LAB / "experiments/SAMEENGCACHESERVE0/manifest.json"
MAX_OUTPUT = 256
SOURCE_NAMES = {
    "grpo_workstation_lab/adapters/same_engine_cached_server.py",
    "grpo_workstation_lab/adapters/same_engine_server.py",
    "grpo_workstation_lab/adapters/same_engine_cache_probe.py",
    "grpo_workstation_lab/adapters/same_engine_generation_probe.py",
    "grpo_workstation_lab/adapters/replay_v3_first.py",
    "grpo_workstation_lab/adapters/qat_train.py",
    "grpo_workstation_lab/adapters/qat_full_update.py",
    "grpo_workstation_lab/adapters/qat_load_probe.py",
    "benchmarks/resum_training.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/cache_utils.py",
}


def validate_code_pins() -> dict:
    row = json.loads(MANIFEST.read_text())
    pins = row.get("code_sha256") or {}
    bridge.require(row.get("id") == "SAMEENGCACHESERVE0" and
                   row.get("frozen_first_input_sha256") == bridge.INPUT_SHA and
                   row.get("base_sha256") == bridge.BASE_SHA and
                   row.get("neutral_sampling") == bridge.NEUTRAL_SAMPLING and
                   row.get("maximum_generated_tokens") == MAX_OUTPUT and
                   row.get("max_model_len") == 65536 and
                   row.get("input_token_ceiling") == 32768 and
                   row.get("output_token_ceiling") == 32768 and
                   row.get("policy_condition") == "zero_adapter" and
                   row.get("qualified_for_optimizer") is False and
                   row.get("long_context_qualified") is False and
                   set(pins) == SOURCE_NAMES,
                   "cached same-engine manifest differs")
    for name, expected in pins.items():
        bridge.require(bridge.file_sha(bridge.ROOT / name) == expected,
                       f"cached same-engine source changed: {name}")
    return row


def generate_all(policy, dist, torch, rank: int, prompt_ids: list[int],
                 eos_ids: set[int], start: float) -> tuple:
    from transformers import DynamicCache

    bridge.require(len(prompt_ids) == 1302, "exact frozen prompt length differs")
    install_cache_forward(policy)
    cache = DynamicCache(config=policy.config)
    expected_sliding = [kind == "sliding_attention"
                        for kind in policy.config.layer_types]
    bridge.require(cache.is_sliding == expected_sliding and any(cache.is_sliding)
                   and not all(cache.is_sliding), "hybrid cache layout differs")
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device="cuda").unsqueeze(0)
    generator = torch.Generator(device="cuda").manual_seed(bridge.SEED) if rank == 0 else None
    generated, raw_scores, sample_scores = [], [], []
    with torch.no_grad():
        for step in range(MAX_OUTPUT):
            bridge._generation_gate(dist, step, start)
            if step == 0:
                input_ids, position = prompt, 0
            else:
                input_ids = torch.tensor([[generated[-1]]], dtype=torch.long,
                                         device="cuda")
                position = len(prompt_ids) + step - 1
            values = next_logprobs(policy, input_ids, cache=cache, position=position)
            weights = values.exp()
            selected = [None]
            if rank == 0:
                selected[0] = int(torch.multinomial(weights, 1,
                                                  generator=generator).item())
            dist.broadcast_object_list(selected, src=0)
            token = selected[0]
            bridge.require(type(token) is int and 0 <= token < values.numel(),
                           "broadcast sampled ID invalid")
            raw = float(values[token].item())
            sampled = math.log(float((weights[token] / weights.sum()).item()))
            bridge.require(math.isfinite(raw) and math.isfinite(sampled),
                           "selected model or sampling logprob nonfinite")
            generated.append(token)
            raw_scores.append(raw)
            sample_scores.append(sampled)
            del values, weights
            bridge.memory_gate(dist, torch, rank, f"after_cached_decode_{step + 1}", 4.0)
            if token in eos_ids:
                break
    bridge.require(cache.get_seq_length() == len(prompt_ids) + len(generated) - 1,
                   "hybrid cache absolute length differs")
    bridge.require(all(layer.keys.shape[-2] <= policy.config.sliding_window - 1
                       if sliding else layer.keys.shape[-2] == cache.get_seq_length()
                       for layer, sliding in zip(cache.layers, cache.is_sliding)),
                   "hybrid cache retention differs")
    bridge._generation_gate(dist, len(generated), start)
    local = {"rank": rank, "ids": generated, "raw": raw_scores,
             "sample": sample_scores, "cache_sequence_length": cache.get_seq_length(),
             "cache_key_lengths": [layer.keys.shape[-2] for layer in cache.layers]}
    rows = [None] * 6
    dist.all_gather_object(rows, local)
    return generated, raw_scores, sample_scores, rows


def run(args: argparse.Namespace) -> None:
    # The original bridge owns the protocol/load/identity gates. Its global
    # entry points are rebound only in this dedicated torchrun process.
    bridge.MANIFEST = MANIFEST
    bridge.MAX_OUTPUT = MAX_OUTPUT
    bridge.validate_code_pins = validate_code_pins
    bridge._generate_all = generate_all
    bridge.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8023)
    run(parser.parse_args())
