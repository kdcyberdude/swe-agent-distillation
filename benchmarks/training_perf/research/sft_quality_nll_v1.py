"""Common-native SFT evaluation on supplied policies; no model factory/loader.

Native attention and accelerator RNG restoration are explicit caller contexts.
This module uses only the pinned SFT FP32-before-softcap scorer, never GRPO's
BF16-before-softcap variant. Padding performs real forwards but contributes0.
"""
from contextlib import nullcontext
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "benchmarks/resum_training.py"
REFERENCE_SHA = "09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7"
if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA:
    raise ValueError("Pinned SFT scorer reference changed")
spec = spec_from_file_location("_sft_quality_resum_reference_v1", REFERENCE)
reference = module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)


def token_digest(examples):
    return hashlib.sha256(json.dumps([{k: e[k] for k in
        ("input_ids", "loss_start", "target_tokens")} for e in examples],
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_fixture(fixture):
    if fixture.get("format") != "sft_quality_eval_v1" or fixture.get("role") != "evaluation_only":
        raise ValueError("Evaluation-only fixture required")
    examples = fixture["examples"]
    if not examples or len({e["example_id"] for e in examples}) != len(examples):
        raise ValueError("Missing or duplicate evaluation examples")
    for example in examples:
        ids, start = example["input_ids"], example["loss_start"]
        if not example.get("evaluation_only") or not 0 < start < len(ids) or len(ids) - start != example["target_tokens"]:
            raise ValueError("Evaluation target mask/role invalid")
        if not all(type(token) is int and token >= 0 for token in ids):
            raise ValueError("Invalid token IDs")
    if (fixture["global_input_tokens"] != sum(len(e["input_ids"]) for e in examples)
        or fixture["global_target_tokens"] != sum(e["target_tokens"] for e in examples)
        or fixture["unique_instances"] != len({e["source"]["instance_id"] for e in examples})
        or fixture["tokens_and_masks_sha256"] != token_digest(examples)):
        raise ValueError("Evaluation counts/token-mask digest changed")
    return examples


def state_digest(policy, optimizer=None):
    """Local adapter/gradient/Adam diagnostics, including existing nonzero grads."""
    digest = hashlib.sha256()
    names = {id(p): name for name, p in policy.named_parameters()}
    def add(value):
        if isinstance(value, torch.Tensor):
            value = value.to_local() if hasattr(value, "to_local") else value
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value):
                digest.update(str(key).encode()); add(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                add(item)
        else:
            digest.update(repr(value).encode())
    for name, parameter in policy.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode()); add(parameter); add(parameter.grad)
    if optimizer is not None:
        for group in optimizer.param_groups:
            add({k: v for k, v in group.items() if k != "params"})
            for parameter in group["params"]:
                add(names[id(parameter)]); add(optimizer.state.get(parameter, {}))
    return digest.hexdigest()


def score_local(policy, fixture, *, hidden, head, config, device, native_context,
                rank=0, world_size=1, optimizer=None, accelerator_rng_context=nullcontext):
    """Score collective-compatible disjoint rows with SFT arithmetic/no backward.

Caller must supply a native_attention context, and for accelerator execution
an accelerator RNG-preservation context. No full base weights are copied or
hashed. Default RNG handling here restores Python and Torch CPU only.
"""
    examples = validate_fixture(fixture)
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid evaluation rank/world")
    if torch.device(device).type != "cpu" and accelerator_rng_context is nullcontext:
        raise ValueError("Accelerator scoring requires an explicit RNG preservation context")
    before = state_digest(policy, optimizer)
    modes = [(module, module.training) for module in policy.modules()]
    cache = config.use_cache
    cpu_rng, python_rng = torch.get_rng_state(), random.getstate()
    records = []
    try:
        policy.eval(); config.use_cache = False
        with native_context(), accelerator_rng_context(), torch.no_grad():
            for index in range(rank, math.ceil(len(examples) / world_size) * world_size, world_size):
                padding = index >= len(examples)
                example = examples[0] if padding else examples[index]
                ids = torch.tensor(example["input_ids"], dtype=torch.long, device=device)
                positions = torch.arange(example["loss_start"], len(ids), device=device)
                logprobs = reference.selected_logprobs(hidden(ids), head, ids, positions,
                    chunk_size=128, softcap=config.final_logit_softcapping)
                if not bool(torch.isfinite(logprobs).all()) or logprobs.numel() != example["target_tokens"]:
                    raise ValueError("Nonfinite or incomplete held-out score")
                records.append({"example_id": example["example_id"], "instance_id": example["source"]["instance_id"],
                    "repo": example["source"]["repo"], "family": example["family"], "rank": rank,
                    "evaluation_index": index,
                    "padding": padding, "physical_target_tokens": example["target_tokens"],
                    "target_tokens": 0 if padding else example["target_tokens"],
                    "input_tokens": 0 if padding else len(ids),
                    "nll_sum": 0. if padding else float(-logprobs.double().sum())})
    finally:
        for module, mode in modes:
            module.training = mode
        config.use_cache = cache
        torch.set_rng_state(cpu_rng); random.setstate(python_rng)
        if state_digest(policy, optimizer) != before:
            raise RuntimeError("Held-out evaluation mutated adapters/gradients/optimizer state")
    return records


def aggregate_nll(records, fixture, *, world_size=1):
    examples = validate_fixture(fixture)
    if world_size < 1:
        raise ValueError("Invalid evaluation world")
    physical_count = math.ceil(len(examples) / world_size) * world_size
    if len(records) != physical_count or {r["evaluation_index"] for r in records} != set(range(physical_count)):
        raise ValueError("Incomplete or duplicate collective-compatible forward calls")
    for record in records:
        index = record["evaluation_index"]
        if record["rank"] != index % world_size or record["padding"] != (index >= len(examples)):
            raise ValueError("Evaluation rank/padding assignment changed")
        if record["padding"] and (record["example_id"] != examples[0]["example_id"]
                or record["physical_target_tokens"] != examples[0]["target_tokens"]
                or record["target_tokens"] or record["input_tokens"] or record["nll_sum"]):
            raise ValueError("Padding must forward the first example with zero metric weight")
    expected = {e["example_id"]: e for e in examples}
    real = [r for r in records if not r["padding"]]
    if len(real) != len(expected) or {r["example_id"] for r in real} != expected.keys():
        raise ValueError("Missing or duplicate real evaluation records")
    for record in real:
        example = expected[record["example_id"]]
        if (record["target_tokens"] != example["target_tokens"] or record["input_tokens"] != len(example["input_ids"])
            or record["example_id"] != examples[record["evaluation_index"]]["example_id"]
            or record["instance_id"] != example["source"]["instance_id"] or record["repo"] != example["source"]["repo"]
            or record["family"] != example["family"] or not math.isfinite(record["nll_sum"]) or record["nll_sum"] < 0):
            raise ValueError("Record counts/source/NLL do not match the fixture")
    def summarize(rows):
        count = sum(r["target_tokens"] for r in rows)
        total = math.fsum(r["nll_sum"] for r in rows)
        return {"target_tokens": count, "nll_sum": total, "nll": total / count}
    groups = {key: {value: summarize([r for r in real if r[key] == value])
                   for value in sorted({r[key] for r in real})} for key in ("instance_id", "repo", "family")}
    return {**summarize(real), "input_tokens": sum(r["input_tokens"] for r in real),
        "real_examples": len(real), "physical_forward_calls": len(records),
        "padding_forward_calls": len(records) - len(real), "per_task": groups["instance_id"],
        "per_repo": groups["repo"], "per_family": groups["family"],
        "macro_task_nll": math.fsum(x["nll"] for x in groups["instance_id"].values()) / len(groups["instance_id"]),
        "scope": "Common-native SFT teacher-forced NLL; no repair/convergence claim"}
