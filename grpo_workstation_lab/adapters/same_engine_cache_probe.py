"""Proposed six-rank, no-update Gemma 4 hybrid-cache equivalence diagnostic.

CPU tests exercise the exact forward adapter on a tiny Gemma 4. GPU use needs
independent review and a parent-issued lease; this file does not launch it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import MethodType

from qat_train import BASE, ROOT, init_qat_fsdp2_policy
from replay_v3_first import BASE_SHA, INPUT_SHA, UUIDS, memory_gate, validate_capture
from same_engine_generation_probe import (cgroup_zero_swap, file_sha,
                                          host_headroom_gib, progress_gate,
                                          validate_frozen_source_files)

LAB = ROOT / "grpo_workstation_lab"
MANIFEST = LAB / "experiments/SAMEENGCACHE0/manifest.json"
STEPS = 2
MEAN_LIMIT = .02
MAX_LIMIT = .10


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def install_cache_forward(policy) -> None:
    """Keep the FSDP root call path while exposing the text model cache API."""
    original_forward = policy.forward

    def forward(self, input_ids, *, past_key_values=None, position_ids=None,
                attention_mask=None):
        if past_key_values is None:
            return original_forward(input_ids)
        return self.text_model(input_ids=input_ids, past_key_values=past_key_values,
                               use_cache=True, position_ids=position_ids,
                               attention_mask=attention_mask).last_hidden_state

    policy.forward = MethodType(forward, policy)


def next_logprobs(policy, input_ids, *, cache=None, position=None):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    kwargs = {}
    if cache is not None:
        require(position is not None and position >= 0, "absolute cache position required")
        kwargs = {"past_key_values": cache,
                  "position_ids": torch.arange(position, position + input_ids.shape[1],
                                               device=input_ids.device).unsqueeze(0),
                  "attention_mask": torch.ones((1, position + input_ids.shape[1]),
                                               device=input_ids.device, dtype=torch.long)}
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        hidden = policy(input_ids, **kwargs)
    logits = policy.lm_head(hidden[:, -1, :]).float().squeeze(0)
    logits = torch.tanh(logits / 30.0) * 30.0
    result = torch.log_softmax(logits, dim=-1)
    require(bool(torch.isfinite(result).all().item()), "nonfinite next-token distribution")
    return result


def comparison(uncached_ids: list[int], cached_ids: list[int],
               uncached_scores: list[float], cached_scores: list[float]) -> dict:
    require(len(uncached_ids) == len(cached_ids) == len(uncached_scores) ==
            len(cached_scores) == STEPS, "two paired samples required")
    require(all(type(value) is int and value >= 0 for value in uncached_ids + cached_ids)
            and all(math.isfinite(value) for value in uncached_scores + cached_scores),
            "invalid sampled IDs or selected scores")
    absolute = [abs(a - b) for a, b in zip(uncached_scores, cached_scores)]
    return {"uncached_ids": uncached_ids, "cached_ids": cached_ids,
            "uncached_raw_logprobs": uncached_scores,
            "cached_raw_logprobs": cached_scores,
            "mean_absolute_nats": sum(absolute) / STEPS,
            "max_absolute_nats": max(absolute),
            "passed": uncached_ids == cached_ids and
                      sum(absolute) / STEPS <= MEAN_LIMIT and max(absolute) <= MAX_LIMIT}


def set_nonzero_adapter(policy, enabled: bool) -> None:
    import torch
    values = [p for name, p in policy.named_parameters()
              if name.endswith("lora_B.weight")]
    require(len(values) == 110, "rank32 q/v LoRA B count differs")
    with torch.no_grad():
        for parameter in values:
            local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
            local.fill_(0.001 if enabled else 0.0)
    require(all(bool(torch.count_nonzero(p.to_local() if hasattr(p, "to_local") else p).item())
                == enabled for p in values), "LoRA B condition did not take effect")


def paired_sample(policy, prompt, seed: int, rank: int, dist, steps: int = STEPS):
    import torch
    from transformers import DynamicCache

    require(steps == STEPS and prompt.ndim == 2 and prompt.shape[0] == 1,
            "one fixed prompt and two steps required")
    cache = DynamicCache(config=policy.config)
    expected_sliding = [kind == "sliding_attention" for kind in policy.config.layer_types]
    require(cache.is_sliding == expected_sliding and any(cache.is_sliding)
            and not all(cache.is_sliding), "hybrid cache layer types differ")
    generated, cached_generated = [], []
    uncached_scores, cached_scores = [], []
    first_distribution = None
    generator = torch.Generator(device=prompt.device).manual_seed(seed) if rank == 0 else None
    cached_generator = torch.Generator(device=prompt.device).manual_seed(seed) if rank == 0 else None
    with torch.no_grad():
        for step in range(steps):
            full_ids = torch.cat((prompt, torch.tensor([generated], device=prompt.device,
                                                       dtype=torch.long)), dim=1)
            uncached = next_logprobs(policy, full_ids)
            if step == 0:
                first_distribution = uncached.detach().clone()
            if step == 0:
                cached = next_logprobs(policy, prompt, cache=cache, position=0)
            else:
                previous = torch.tensor([[generated[-1]]], device=prompt.device)
                cached = next_logprobs(policy, previous, cache=cache,
                                       position=prompt.shape[1] + step - 1)
            selected = [None]
            if rank == 0:
                selected[0] = [int(torch.multinomial(uncached.exp(), 1,
                                                    generator=generator).item()),
                               int(torch.multinomial(cached.exp(), 1,
                                                    generator=cached_generator).item())]
            dist.broadcast_object_list(selected, src=0)
            token, cached_token = selected[0]
            require(all(type(value) is int and 0 <= value < uncached.numel()
                        for value in (token, cached_token)), "sampled ID invalid")
            uncached_scores.append(float(uncached[token].item()))
            cached_scores.append(float(cached[token].item()))
            generated.append(token)
            cached_generated.append(cached_token)
    require(cache.get_seq_length() == prompt.shape[1] + steps - 1,
            "absolute hybrid cache sequence length differs")
    return generated, cached_generated, uncached_scores, cached_scores, cache, first_distribution


def run(output_dir: Path) -> None:
    require(os.environ.get("QAT_LAB_GPU_LEASE") == "1" and
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5",
            "parent six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity
    from qat_load_probe import model_counts

    rank = int(os.environ["LOCAL_RANK"])
    require(rank in range(6), "six ranks required")
    identity = verify_rank_device_identity(rank)
    require(identity["gpu_uuid"] == UUIDS[rank], "physical GPU UUID differs")
    torch.cuda.set_device(rank)
    total_gib = torch.cuda.get_device_properties(rank).total_memory / 2**30
    peak_estimate = 23.0 if rank in (0, 1, 5) else 21.0
    allocator_cap = 22.0 if rank in (0, 1, 5) else 20.0
    require(peak_estimate + 2.0 <= total_gib, "physical VRAM reserve infeasible")
    torch.cuda.set_per_process_memory_fraction(allocator_cap / total_gib, rank)
    dist.init_process_group("nccl")
    start = time.monotonic()
    try:
        require(dist.get_world_size() == 6, "six ranks required")
        payload = [None]
        if rank == 0:
            try:
                manifest = json.loads(MANIFEST.read_text())
                require(manifest["id"] == "SAMEENGCACHE0" and
                        manifest["status"] == "reviewed_gpu_ready" and
                        manifest["steps_per_condition"] == STEPS and
                        manifest["base_sha256"] == BASE_SHA and
                        manifest["frozen_input_sha256"] == INPUT_SHA,
                        "cache probe manifest differs")
                require(set(manifest["code_sha256"]) == {
                    "grpo_workstation_lab/adapters/same_engine_cache_probe.py",
                    "grpo_workstation_lab/tests/test_same_engine_cache_probe.py",
                    "benchmarks/resum_training.py",
                    "grpo_workstation_lab/adapters/qat_train.py",
                    "grpo_workstation_lab/adapters/qat_load_probe.py",
                    "grpo_workstation_lab/adapters/qat_full_update.py",
                    "grpo_workstation_lab/adapters/replay_v3_first.py",
                    "grpo_workstation_lab/adapters/same_engine_generation_probe.py",
                    "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py",
                    "benchmarks/.venv/lib/python3.12/site-packages/transformers/cache_utils.py",
                }, "cache probe source pin set differs")
                for name, expected in manifest["code_sha256"].items():
                    require(file_sha(ROOT / name) == expected,
                            f"cache probe source changed: {name}")
                require(not output_dir.exists(), "cache probe output already exists")
                validate_frozen_source_files()
                case = validate_capture()
                require(file_sha(BASE / "model.safetensors") == BASE_SHA,
                        "packed QAT base changed")
                require(host_headroom_gib() >= 160, "host RAM headroom too low")
                cgroup_zero_swap()
                payload[0] = {"prompt": case["prompt"], "seed": manifest["seed"]}
            except Exception as exc:
                payload[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(payload, src=0)
        require("error" not in payload[0], str(payload[0].get("error")))
        memory_gate(dist, torch, rank, "before_load", 22.0)
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        require(policy.config.final_logit_softcapping == 30 and
                policy.config.sliding_window == 1024, "QAT text config differs")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        counts = model_counts(policy)
        require(counts["frozen_base_parameters"] == 30697345280 and
                counts["lora_parameters"] == 43827200 and
                policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                "exact rank32 tied policy differs")
        install_cache_forward(policy)
        memory_gate(dist, torch, rank, "before_probe", 6.0)
        prompt = torch.tensor(payload[0]["prompt"], device="cuda", dtype=torch.long).unsqueeze(0)
        require(prompt.shape[1] == 1302, "frozen prompt length differs")
        results = {}
        zero_distribution = None
        for index, condition in enumerate(("zero", "nonzero")):
            progress_gate(dist, index, start)
            set_nonzero_adapter(policy, condition == "nonzero")
            ids, cached_ids, raw, cached, cache, first_distribution = paired_sample(
                policy, prompt, payload[0]["seed"], rank, dist)
            result = comparison(ids, cached_ids, raw, cached)
            if condition == "zero":
                zero_distribution = first_distribution
            else:
                effect = float((first_distribution - zero_distribution).abs().max().item())
                selected_effect = float(abs(first_distribution[results["zero"]["uncached_ids"][0]]
                                            - zero_distribution[results["zero"]["uncached_ids"][0]]).item())
                result["zero_to_nonzero_max_logprob_delta_nats"] = effect
                result["zero_to_nonzero_zero_selected_delta_nats"] = selected_effect
                result["nonzero_adapter_effect_verified"] = math.isfinite(effect) and effect >= 1e-4
                result["passed"] = result["passed"] and result["nonzero_adapter_effect_verified"]
            result["cache_is_sliding"] = cache.is_sliding
            result["cache_key_lengths"] = [layer.keys.shape[-2] for layer in cache.layers]
            require(all(length <= policy.config.sliding_window - 1
                        if sliding else length == prompt.shape[1] + STEPS - 1
                        for sliding, length in zip(cache.is_sliding, result["cache_key_lengths"])),
                    "sliding/full cache retention differs")
            results[condition] = result
            del cache
            memory_gate(dist, torch, rank, f"after_{condition}", 4.0)
            progress_gate(dist, index + 1, start)
        set_nonzero_adapter(policy, False)
        local = {"rank": rank, "identity": identity, "conditions": results,
                 "elapsed_seconds": time.monotonic() - start,
                 "manifest_sha256": file_sha(MANIFEST)}
        rows = [None] * 6
        dist.all_gather_object(rows, local)
        rank0_behavior = {condition: [comparison(
            rows[0]["conditions"][condition]["uncached_ids"],
            row["conditions"][condition]["cached_ids"],
            rows[0]["conditions"][condition]["uncached_raw_logprobs"],
            row["conditions"][condition]["cached_raw_logprobs"])
            for row in rows] for condition in ("zero", "nonzero")}
        passed = (all(all(value["passed"] for value in row["conditions"].values())
                      for row in rows) and
                  all(all(value["passed"] for value in values)
                      for values in rank0_behavior.values()))
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=False)
            (output_dir / "result.json").write_text(json.dumps({
                "status": "passed" if passed else "failed_numerical_gate",
                "rows": rows, "rank0_behavior_vs_each_cached_rank": rank0_behavior,
                "optimizer_step": False, "qualified_for_optimizer": False,
                "long_context_qualified": False}, indent=2) + "\n")
        require(passed, "cached/uncached numerical gate failed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
