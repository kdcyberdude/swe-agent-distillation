"""Segmented ReSum-GRPO arithmetic and a gated Gemma 4 LoRA training probe.

This file never launches an agent or invents rewards. A real training input must
contain exact policy token IDs and log probabilities captured during collection.
Run ``uv run --python benchmarks/.venv/bin/python benchmarks/resum_training.py
--help`` for commands. The GPU probe is opt-in and infrastructure-only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/gemma-4-31b-it"
GROUP_CHECKPOINT_HELPER = ROOT / "benchmarks/patches/resum_group_checkpoint_candidate.py"
CHUNKED_LORA_HELPER = ROOT / "benchmarks/patches/resum_lora_chunk_candidate.py"


def base_checkpoint_sha256(base: Path) -> str:
    """Digest the BF16 config, index, and every indexed weight shard."""
    index_path = base / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shards = sorted(set(index["weight_map"].values()))
    digest = hashlib.sha256()
    for path in [base / "config.json", index_path, *(base / name for name in shards)]:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(_file_sha256(path)))
    return digest.hexdigest()
# The installed Flex Triton kernel exceeds 99 KiB shared memory at its
# default three pipeline stages with Gemma 4 global head dimension 512.
FLEX_KERNEL_OPTIONS = {"num_stages": 1, "BLOCK_M": 32, "BLOCK_N": 32,
                       "bwd_BLOCK_M1": 16, "bwd_BLOCK_N1": 16,
                       "bwd_BLOCK_M2": 16, "bwd_BLOCK_N2": 16}


def host_available_gib() -> float:
    """Linux's reclaimable host-memory estimate, including page cache."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024 / 2**30
    raise RuntimeError("Cannot read host MemAvailable")


@contextlib.contextmanager
def measured_save_on_cpu(stats: dict[str, Any], *, min_host_available_gib: float,
                         pin_memory: bool = True):
    """Count CUDA tensors copied by PyTorch CPU offload hooks."""
    import torch
    from torch.autograd.graph import saved_tensors_hooks

    available = host_available_gib()
    if available < min_host_available_gib:
        raise RuntimeError(f"Host MemAvailable {available:.1f} GiB below guard "
                           f"{min_host_available_gib:.1f} GiB")
    stats.update(cuda_bytes=0, cuda_tensors=0, shapes=Counter(),
                 lowest_host_available_gib=available)
    offload = torch.autograd.graph.save_on_cpu(pin_memory=pin_memory)
    next_host_check = 256 * 2**20

    def pack(tensor: Any) -> Any:
        nonlocal next_host_check
        if tensor.device.type == "cuda":
            size = tensor.numel() * tensor.element_size()
            stats["cuda_bytes"] += size
            stats["cuda_tensors"] += 1
            stats["shapes"][(str(tuple(tensor.shape)), str(tensor.dtype))] += size
            if stats["cuda_bytes"] >= next_host_check:
                free = host_available_gib()
                stats["lowest_host_available_gib"] = min(
                    stats["lowest_host_available_gib"], free)
                if free < min_host_available_gib:
                    raise RuntimeError(f"Host MemAvailable {free:.1f} GiB below guard "
                                       f"{min_host_available_gib:.1f} GiB")
                next_host_check = stats["cuda_bytes"] + 256 * 2**20
        return offload.pack_hook(tensor)

    with saved_tensors_hooks(pack, offload.unpack_hook):
        yield


@dataclass(frozen=True)
class Segment:
    input_ids: tuple[int, ...]
    action_mask: tuple[bool, ...]
    old_logprobs: tuple[float | None, ...]
    resum_segment_index: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Segment":
        ids = tuple(data["input_ids"])
        mask = tuple(bool(x) for x in data["action_mask"])
        old = tuple(data["old_logprobs"])
        if len(ids) < 2 or len(ids) != len(mask) or len(ids) != len(old):
            raise ValueError("input_ids, action_mask and old_logprobs must align")
        if mask[0]:
            raise ValueError("The first token has no previous position to predict it")
        if not any(mask):
            raise ValueError("A segment needs at least one policy-generated token")
        if any((not isinstance(x, int) or x < 0) for x in ids):
            raise ValueError("input_ids must be nonnegative token IDs")
        for is_action, logprob in zip(mask, old):
            if is_action != (logprob is not None):
                raise ValueError("old_logprobs must be present only for action tokens")
            if logprob is not None and not math.isfinite(logprob):
                raise ValueError("old_logprobs must be finite")
        index = data.get("resum_segment_index", 0)
        if not isinstance(index, int) or index < 0:
            raise ValueError("resum_segment_index must be a nonnegative integer")
        return cls(ids, mask, old, index)

    @property
    def action_count(self) -> int:
        return sum(self.action_mask)


@dataclass(frozen=True)
class Rollout:
    task_id: str
    rollout_id: str
    policy_version: str
    policy_base: str
    policy_precision: str
    policy_checkpoint: str
    base_checkpoint_sha256: str
    reward: float
    reward_source: str
    segments: tuple[Segment, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rollout":
        reward = data["reward"]
        if not isinstance(reward, (float, int)) or not math.isfinite(reward):
            raise ValueError("reward must be finite")
        segments = tuple(Segment.from_dict(x) for x in data["segments"])
        if not segments:
            raise ValueError("A rollout needs at least one generated segment")
        for key in ("task_id", "rollout_id", "policy_version", "policy_base",
                    "policy_precision", "policy_checkpoint", "base_checkpoint_sha256",
                    "reward_source"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"{key} must be a nonempty string")
        if (data["policy_checkpoint"] == "unknown" or
                not re.fullmatch(r"[0-9a-f]{64}", data["base_checkpoint_sha256"])):
            raise ValueError("Unknown policy checkpoint or invalid BF16 base digest")
        return cls(data["task_id"], data["rollout_id"], data["policy_version"],
                   data["policy_base"], data["policy_precision"], data["policy_checkpoint"],
                   data["base_checkpoint_sha256"],
                   float(reward),
                   data["reward_source"], segments)

    @property
    def action_count(self) -> int:
        return sum(s.action_count for s in self.segments)


def load_rollouts(path: Path, *, expected_group_size: int = 4,
                  expected_policy_version: str | None = None) -> list[Rollout]:
    records = json.loads(path.read_text())
    if not isinstance(records, list):
        raise ValueError("Input must be a JSON array of complete rollouts")
    rollouts = [Rollout.from_dict(x) for x in records]
    ids = [(r.task_id, r.rollout_id) for r in rollouts]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task/rollout pair")
    groups: dict[str, list[Rollout]] = {}
    for rollout in rollouts:
        groups.setdefault(rollout.task_id, []).append(rollout)
    if not groups or any(len(group) != expected_group_size for group in groups.values()):
        raise ValueError(f"Every task needs exactly {expected_group_size} independent rollouts")
    versions = {r.policy_version for r in rollouts}
    if len(versions) != 1 or (expected_policy_version is not None and versions != {expected_policy_version}):
        raise ValueError("All rollouts in an update must come from its one frozen policy version")
    if any(r.reward_source == "synthetic" for r in rollouts):
        raise ValueError("Synthetic rewards cannot be used for a real GRPO update")
    if {(r.policy_base, r.policy_precision) for r in rollouts} != {("gemma-4-31b-it", "bf16")}:
        raise ValueError("Rollout logprobs must come from the BF16 Gemma 4 training base")
    if len({r.policy_checkpoint for r in rollouts}) != 1:
        raise ValueError("Mixed policy checkpoint IDs in one update")
    if len({r.base_checkpoint_sha256 for r in rollouts}) != 1:
        raise ValueError("Mixed BF16 base checkpoint digests in one update")
    return rollouts


def require_base_checkpoint(rollouts: list[Rollout], base: Path) -> str:
    actual = base_checkpoint_sha256(base)
    if rollouts[0].base_checkpoint_sha256 != actual:
        raise ValueError("Trainer BF16 base differs from rollout checkpoint digest")
    return actual


def rollout_advantages(rollouts: list[Rollout]) -> dict[tuple[str, str], float]:
    """Normalize final rewards per task, before broadcasting to its segments."""
    groups: dict[str, list[Rollout]] = {}
    for rollout in rollouts:
        groups.setdefault(rollout.task_id, []).append(rollout)
    advantages = {}
    for task_id, group in groups.items():
        mean = sum(r.reward for r in group) / len(group)
        variance = sum((r.reward - mean) ** 2 for r in group) / len(group)
        std = math.sqrt(variance)
        for rollout in group:
            advantages[(task_id, rollout.rollout_id)] = (
                (rollout.reward - mean) / std if std > 0 else 0.0
            )
    return advantages


def segment_schedule(rollouts: list[Rollout], advantages: dict[tuple[str, str], float],
                     *, rank: int, world_size: int,
                     shortest_padding: bool = False) -> list[tuple[Rollout, Segment, float, bool]]:
    """One segment per rank/round; zero-loss padding keeps FSDP collectives aligned."""
    if not 0 <= rank < world_size:
        raise ValueError("Invalid rank/world_size")
    flat = [(r, segment, advantages[(r.task_id, r.rollout_id)])
            for r in rollouts for segment in r.segments]
    if not flat:
        raise ValueError("No segments")
    padding = min(flat, key=lambda item: len(item[1].input_ids)) if shortest_padding else flat[0]
    rounds = math.ceil(len(flat) / world_size)
    result = []
    for iteration in range(rounds):
        index = iteration * world_size + rank
        if index < len(flat):
            rollout, segment, advantage = flat[index]
            result.append((rollout, segment, advantage, True))
        else:
            result.append((padding[0], padding[1], 0.0, False))
    return result


def compaction_denominators(rollouts: list[Rollout]) -> tuple[dict[tuple[str, str, int], int], int]:
    """Policy-token count per compaction interval and total nonempty intervals."""
    counts: dict[tuple[str, str, int], int] = {}
    for rollout in rollouts:
        for call in rollout.segments:
            key = (rollout.task_id, rollout.rollout_id, call.resum_segment_index)
            counts[key] = counts.get(key, 0) + call.action_count
    return counts, len(counts)


def request_compaction_map(requests: list[dict[str, Any]]) -> dict[tuple[str, int], tuple[dict[str, Any], int]]:
    """Map each agent call to the count of completed summary requests before it."""
    result = {}
    compaction_index = 0
    for request in requests:
        if request.get("request_kind") == "summary":
            compaction_index += 1
        elif request.get("request_kind") == "agent":
            key = (request["rollout_id"], request["segment_index"])
            if key in result:
                raise ValueError(f"Duplicate context request {key}")
            result[key] = (request, compaction_index)
    return result


def selected_logprobs(hidden: Any, head: Any, input_ids: Any, action_positions: Any,
                      *, chunk_size: int, softcap: float | None) -> Any:
    """Compute only selected next-token logprobs, with bounded vocab logits.

    ``action_positions`` indexes generated tokens; hidden[position - 1] predicts
    input_ids[position]. For Gemma 4 the tanh logit softcap precedes log_softmax.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    results = []
    for positions in action_positions.split(chunk_size):
        preceding = hidden.index_select(0, positions - 1)
        targets = input_ids.index_select(0, positions).unsqueeze(-1)

        def one_chunk(states: Any, labels: Any) -> Any:
            logits = head(states).float()
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            return torch.log_softmax(logits, dim=-1).gather(-1, labels).squeeze(-1)

        # Checkpointing recomputes each chunk during backward instead of keeping
        # all [chunk, 262144] logits/log_softmax tensors alive until backward.
        results.append(checkpoint(one_chunk, preceding, targets, use_reentrant=False))
    return torch.cat(results)


def clipped_grpo_loss(new_logprobs: Any, old_logprobs: Any, advantage: float,
                      *, clip_epsilon: float) -> Any:
    import torch

    if not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be between zero and one")
    log_ratio = new_logprobs.float() - old_logprobs.float()
    ratio = torch.exp(log_ratio.clamp(-20, 20))
    weighted = ratio * advantage
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage
    return -torch.minimum(weighted, clipped).sum()


def segment_loss(model: Any, segment: Segment, advantage: float, *,
                 compaction_action_count: int, compaction_count: int,
                 chunk_size: int, clip_epsilon: float, device: Any) -> Any:
    import torch

    ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
    positions = torch.tensor([i for i, active in enumerate(segment.action_mask) if active],
                             dtype=torch.long, device=device)
    old = torch.tensor([segment.old_logprobs[i] for i in positions.tolist()],
                       dtype=torch.float32, device=device)
    hidden = model(ids.unsqueeze(0)).squeeze(0)
    new = selected_logprobs(hidden, model.lm_head, ids, positions,
                            chunk_size=chunk_size, softcap=model.config.final_logit_softcapping)
    return clipped_grpo_loss(new, old, advantage, clip_epsilon=clip_epsilon) / (
        compaction_action_count * compaction_count
    )


def make_policy(base: Path, *, rank: int = 32, alpha: int = 64,
                attention_backend: str = "sdpa") -> Any:
    """Build text-only Gemma 4 and q/v LoRA on meta; no GPU memory yet."""
    import torch
    from torch import nn
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    config = AutoConfig.from_pretrained(base).text_config
    config.use_cache = False
    if attention_backend not in ("sdpa", "flex_attention"):
        raise ValueError(f"Unsupported training attention backend: {attention_backend}")
    config._attn_implementation = attention_backend

    class LoRALinear(nn.Module):
        def __init__(self, original: nn.Linear):
            super().__init__()
            self.base_layer = original
            self.lora_A = nn.Linear(original.in_features, rank, bias=False)
            self.lora_B = nn.Linear(rank, original.out_features, bias=False)
            self.scaling = alpha / rank

        def forward(self, x: Any) -> Any:
            delta = self.lora_B(self.lora_A(x.float())) * self.scaling
            return self.base_layer(x) + delta.to(x.dtype)

    class Policy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.text_model = Gemma4TextModel(config)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.lm_head.weight = self.text_model.embed_tokens.weight
            for layer in self.text_model.layers:
                for name in ("q_proj", "v_proj"):
                    parent = layer.self_attn
                    original = getattr(parent, name)
                    if isinstance(original, nn.Linear):
                        setattr(parent, name, LoRALinear(original))
            for param in self.parameters():
                param.requires_grad_(False)
            for name, param in self.named_parameters():
                if name.endswith(("lora_A.weight", "lora_B.weight")):
                    param.requires_grad_(True)

        def forward(self, input_ids: Any) -> Any:
            attention_options = ({"kernel_options": FLEX_KERNEL_OPTIONS}
                                 if self.config._attn_implementation == "flex_attention" else {})
            return self.text_model(input_ids=input_ids, use_cache=False,
                                   **attention_options).last_hidden_state

    with torch.device("meta"):
        return Policy()


def checkpoint_key(policy_key: str) -> str | None:
    if policy_key == "lm_head.weight":
        return "model.language_model.embed_tokens.weight"
    if not policy_key.startswith("text_model."):
        return None
    key = policy_key.removeprefix("text_model.")
    if key.endswith(("lora_A.weight", "lora_B.weight")):
        return None
    key = key.replace(".base_layer.weight", ".weight")
    return "model.language_model." + key


def peft_key(policy_key: str) -> str:
    # The served checkpoint is Gemma4ForConditionalGeneration, whose language
    # model sits under model.language_model (not CausalLM's plain model).
    return "base_model.model.model.language_model." + policy_key.removeprefix("text_model.")


def materialize_nonpersistent_buffers(policy: Any, device: Any) -> None:
    """Restore deterministic Gemma buffers absent from its safetensors index."""
    import torch
    from torch import nn
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    policy.text_model.embed_tokens.embed_scale = nn.Buffer(
        torch.tensor(math.sqrt(policy.config.hidden_size), device=device), persistent=False
    )
    fresh_rotary = Gemma4TextRotaryEmbedding(policy.config)
    for name, value in fresh_rotary.named_buffers():
        setattr(policy.text_model.rotary_emb, name,
                nn.Buffer(value.to(device), persistent=False))


def init_fsdp2_policy(policy: Any, base: Path, *, seed: int = 7,
                      cpu_offload_first_layers: int = 0) -> tuple[Any, Any]:
    """Shard meta parameters, then load only rank-local BF16 shards from safetensors.

    Each rank opens source tensors on CPU one at a time. No rank first moves the
    entire 31B model to a GPU. Frozen tied embeddings/head stay replicated.
    """
    import torch
    from safetensors import safe_open
    from torch.distributed import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy, fully_shard
    from torch.distributed.tensor import DTensor, distribute_tensor

    mesh = init_device_mesh("cuda", (torch.distributed.get_world_size(),))
    tied = policy.text_model.embed_tokens.weight
    if cpu_offload_first_layers not in (0, 24, 48, 60):
        raise ValueError("Diagnostic parameter offload permits 0, 24, 48, or 60 text layers")
    for index, layer in enumerate(policy.text_model.layers):
        offload = (CPUOffloadPolicy(pin_memory=False) if index < cpu_offload_first_layers
                   else OffloadPolicy())
        fully_shard(layer, mesh=mesh, offload_policy=offload)
    fully_shard(policy, mesh=mesh, ignored_params={tied})
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    open_files = {}
    state = policy.state_dict()
    loaded = {}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    try:
        for name, target in state.items():
            source = checkpoint_key(name)
            if source is None:
                if name.endswith("lora_A.weight"):
                    value = torch.empty(target.shape, dtype=torch.float32)
                    torch.nn.init.kaiming_uniform_(value, a=math.sqrt(5), generator=generator)
                elif name.endswith("lora_B.weight"):
                    value = torch.zeros(target.shape, dtype=torch.float32)
                elif name.endswith("layer_scalar"):
                    value = torch.ones(target.shape, dtype=torch.bfloat16)
                else:
                    raise KeyError(f"No checkpoint mapping for {name}")
            else:
                file = index.get(source)
                if file is None:
                    raise KeyError(f"Missing pretrained tensor: {source}")
                if name == "lm_head.weight" and "text_model.embed_tokens.weight" in loaded:
                    loaded[name] = loaded["text_model.embed_tokens.weight"]
                    continue
                if file not in open_files:
                    open_files[file] = safe_open(base / file, framework="pt", device="cpu")
                value = open_files[file].get_tensor(source)
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(f"Shape mismatch for {name}: {value.shape} vs {target.shape}")
            if isinstance(target, DTensor):
                shard = distribute_tensor(value, target.device_mesh, target.placements)
                # assign=True replaces FSDP's meta shard. With pageable offload,
                # PyTorch 2.13 does not migrate a newly assigned CUDA shard to CPU.
                if name.startswith("text_model.layers.") and int(name.split(".")[2]) < cpu_offload_first_layers:
                    shard = shard.cpu()
                loaded[name] = shard.requires_grad_(target.requires_grad)
            else:
                loaded[name] = value.to(device="cuda", dtype=(
                    torch.float32 if name.endswith(("lora_A.weight", "lora_B.weight"))
                    else torch.bfloat16
                ))
            del value
        policy.load_state_dict(loaded, strict=True, assign=True)
    finally:
        open_files.clear()
        loaded.clear()
    # assign=True may create two Parameter objects for one tied checkpoint tensor.
    policy.lm_head.weight = policy.text_model.embed_tokens.weight
    # These buffers are deliberately absent from safetensors because they are
    # deterministic non-persistent values. A meta construction leaves them on
    # meta even after strict state_dict loading; initialize them explicitly.
    device = torch.device("cuda", torch.cuda.current_device())
    materialize_nonpersistent_buffers(policy, device)
    meta_left = [name for name, value in policy.named_buffers() if value.is_meta]
    meta_left += [name for name, value in policy.named_parameters() if value.is_meta]
    if meta_left:
        raise RuntimeError(f"Uninitialized meta tensors: {meta_left}")
    return policy, mesh


def adapter_state(policy: Any) -> dict[str, Any]:
    """Gather only the small LoRA matrices on all ranks for PEFT/vLLM export."""
    from torch.distributed.tensor import DTensor

    result = {}
    for name, value in policy.state_dict().items():
        if name.endswith(("lora_A.weight", "lora_B.weight")):
            result[peft_key(name)] = (
                value.to("cuda").full_tensor().detach().cpu() if isinstance(value, DTensor)
                else value.detach().cpu()
            )
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_adapter_manifest(adapter_dir: Path, expected_tensor_sha256: str) -> None:
    """Check adapter identity and file integrity before serving or resuming."""
    manifest = json.loads((adapter_dir / "adapter_manifest.json").read_text())
    if manifest.get("tensor_sha256") != expected_tensor_sha256:
        raise ValueError("Adapter tensor checksum does not match requested policy checkpoint")
    actual_file_sha256 = _file_sha256(adapter_dir / "adapter_model.safetensors")
    if manifest.get("safetensors_file_sha256") != actual_file_sha256:
        raise ValueError("Adapter safetensors file checksum mismatch")


def save_adapter(policy: Any, output: Path, *, rank: int, alpha: int, base: Path) -> str:
    import torch.distributed as dist
    from safetensors.torch import save_file

    weights = adapter_state(policy)
    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(name.encode())
        digest.update(weights[name].contiguous().numpy().tobytes())
    checksum = digest.hexdigest()
    if dist.get_rank() == 0:
        output.mkdir(parents=True, exist_ok=True)
        adapter_file = output / "adapter_model.safetensors"
        save_file(weights, adapter_file)
        (output / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": str(base.resolve()),
            "bias": "none", "inference_mode": True, "lora_alpha": alpha,
            "lora_dropout": 0.0, "peft_type": "LORA", "r": rank,
            "target_modules": ["q_proj", "v_proj"], "task_type": "CAUSAL_LM",
        }, indent=2) + "\n")
        (output / "adapter_manifest.json").write_text(json.dumps({
            "tensor_sha256": checksum,
            "safetensors_file_sha256": _file_sha256(adapter_file),
        }, indent=2) + "\n")
    dist.barrier()
    return checksum


def _prepare_adapter_reload(optimizer: Any, device: Any) -> None:
    """Release step-only memory before the full-model reload comparison."""
    import gc
    import torch
    import torch.distributed as dist

    before_allocated = torch.cuda.memory_allocated(device) / 2**30
    before_reserved = torch.cuda.memory_reserved(device) / 2**30
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    free_gib = torch.cuda.mem_get_info(device)[0] / 2**30
    minimum_free = torch.tensor(free_gib, dtype=torch.float64, device=device)
    dist.all_reduce(minimum_free, op=dist.ReduceOp.MIN)
    record = {"event": "adapter_reload_memory", "rank": dist.get_rank(),
              "before_allocated_gib": before_allocated,
              "before_reserved_gib": before_reserved,
              "after_allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
              "after_reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
              "device_free_gib": free_gib,
              "minimum_device_free_gib": minimum_free.item()}
    print(json.dumps(record), flush=True)
    if minimum_free.item() < 1.0:
        raise RuntimeError(f"Adapter reload has under 1 GiB GPU headroom: {record}")


def verify_adapter_reload(policy: Any, adapter_dir: Path, *, rank: int) -> bool:
    """Reload exported matrices into the live FSDP model and compare outputs."""
    import torch
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, distribute_tensor

    device = torch.device("cuda", torch.cuda.current_device())
    probe_ids = torch.tensor([[2, 105, 107, 106]], device=device)
    with torch.no_grad():
        original = policy(probe_ids).detach().clone()
    current = policy.state_dict()
    first_b = next((value for name, value in current.items()
                    if name.endswith("lora_B.weight")), None)
    if first_b is None:
        raise RuntimeError("No LoRA B matrix found")
    before = first_b.clone()
    with torch.no_grad():
        first_b.add_(0.125)
    if torch.equal(first_b, before):
        raise RuntimeError("Adapter perturbation did not change the state")
    path = adapter_dir / "adapter_model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as reader:
        with torch.no_grad():
            for name, target in current.items():
                if not name.endswith(("lora_A.weight", "lora_B.weight")):
                    continue
                value = reader.get_tensor(peft_key(name))
                if isinstance(target, DTensor):
                    replacement = distribute_tensor(value, target.device_mesh, target.placements)
                    if target.to_local().device.type == "cpu":
                        replacement = replacement.cpu()
                else:
                    replacement = value.to(device)
                target.copy_(replacement)
    with torch.no_grad():
        restored = policy(probe_ids)
    return bool(torch.equal(original, restored) and torch.equal(first_b, before))


def load_adapter(policy: Any, adapter_dir: Path) -> None:
    import torch
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, distribute_tensor

    current = policy.state_dict()
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt", device="cpu") as reader:
        names = {peft_key(name) for name in current
                 if name.endswith(("lora_A.weight", "lora_B.weight"))}
        if names != set(reader.keys()):
            raise ValueError("Adapter keys do not match the trainer's LoRA targets")
        with torch.no_grad():
            for name, target in current.items():
                if not name.endswith(("lora_A.weight", "lora_B.weight")):
                    continue
                value = reader.get_tensor(peft_key(name))
                if isinstance(target, DTensor):
                    replacement = distribute_tensor(value, target.device_mesh, target.placements)
                    if target.to_local().device.type == "cpu":
                        replacement = replacement.cpu()
                else:
                    replacement = value.to(target.device)
                target.copy_(replacement)


def audit_old_logprobs(policy: Any, rollouts: list[Rollout], *, device: Any,
                       chunk_size: int, mean_limit: float, max_limit: float) -> dict[str, Any]:
    """Compare captured BF16 vLLM raw logprobs with the loaded HF policy."""
    import torch
    import torch.distributed as dist

    segments = [(rollout, segment) for rollout in rollouts for segment in rollout.segments]
    if not segments:
        raise ValueError("Old-logprob audit needs at least one segment")
    candidates = (min(range(len(segments)), key=lambda i: len(segments[i][1].input_ids)),
                  max(range(len(segments)), key=lambda i: len(segments[i][1].input_ids)),
                  next((i for i, (_, segment) in enumerate(segments)
                        if segment.resum_segment_index > 0), None))
    sample_indices = []
    for candidate in candidates:
        if candidate is not None and candidate not in sample_indices:
            sample_indices.append(candidate)

    was_training = policy.training
    policy.eval()
    results = []
    diagnostic_samples = []
    total_delta = 0.0
    total_tokens = 0
    maximum_delta = 0.0
    finite = True
    exceeded = False
    try:
        with torch.no_grad():
            # Every FSDP rank runs the same forwards before any threshold vote.
            for index in sample_indices:
                rollout, segment = segments[index]
                ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
                positions = torch.tensor(
                    [i for i, active in enumerate(segment.action_mask) if active][:32],
                    dtype=torch.long, device=device)
                old = torch.tensor([segment.old_logprobs[i] for i in positions.tolist()],
                                   dtype=torch.float32, device=device)
                hidden = policy(ids.unsqueeze(0)).squeeze(0)
                new = selected_logprobs(hidden, policy.lm_head, ids, positions,
                                        chunk_size=chunk_size,
                                        softcap=policy.config.final_logit_softcapping)
                delta = (new - old).abs()
                sample_finite = torch.isfinite(delta).all().item()
                mean_delta = delta.mean().item()
                max_delta = delta.max().item()
                finite &= sample_finite
                exceeded |= mean_delta > mean_limit or max_delta > max_limit
                total_delta += delta.sum().item()
                total_tokens += len(positions)
                maximum_delta = max(maximum_delta, max_delta)
                results.append({"task_id": rollout.task_id, "rollout_id": rollout.rollout_id,
                                "resum_segment_index": segment.resum_segment_index,
                                "sequence_tokens": len(ids), "selected_tokens": len(positions),
                                "mean_abs_logprob_delta": mean_delta,
                                "max_abs_logprob_delta": max_delta})
                signed = (new.float() - old).detach()
                valid = signed[torch.isfinite(signed)]
                levels = torch.tensor([0., .25, .5, .75, 1.], device=device)
                quantiles = (torch.quantile(valid, levels).tolist() if valid.numel()
                             else [None] * len(levels))
                diagnostic_samples.append({
                    "task_id": rollout.task_id, "rollout_id": rollout.rollout_id,
                    "resum_segment_index": segment.resum_segment_index,
                    "tokens": [{"action_position": position, "token_id": token_id,
                                "vllm_raw_logprob": old_logprob,
                                "hf_raw_logprob": new_logprob,
                                "signed_delta_hf_minus_vllm": signed_delta}
                               for position, token_id, old_logprob, new_logprob, signed_delta
                               in zip(positions.tolist(), ids[positions].tolist(), old.tolist(),
                                      new.tolist(), signed.tolist())],
                    "finite_signed_delta_quantiles": dict(zip(
                        ("p0", "p25", "p50", "p75", "p100"), quantiles)),
                    "nonfinite_delta_count": signed.numel() - valid.numel()})
                del hidden, new, delta
    finally:
        policy.train(was_training)
    result = {"samples": results, "sample_count": len(results),
              "selected_tokens": total_tokens,
              "mean_abs_logprob_delta": total_delta / total_tokens,
              "max_abs_logprob_delta": maximum_delta}
    failed = (not finite or exceeded or result["mean_abs_logprob_delta"] > mean_limit or
              result["max_abs_logprob_delta"] > max_limit)
    if dist.is_available() and dist.is_initialized():
        vote = torch.tensor(int(failed), dtype=torch.int32, device=device)
        dist.all_reduce(vote, op=dist.ReduceOp.MAX)
        failed = bool(vote.item())
    print(json.dumps({"event": "pre_update_logprob_parity_diagnostic",
                      "rank": dist.get_rank() if dist.is_available() and dist.is_initialized() else 0,
                      "samples": diagnostic_samples}), flush=True)
    if failed:
        raise RuntimeError(f"HF/vLLM raw logprob drift exceeds limits: {result}")
    return result


def _init_distributed(*, three_5090_rank_diagnostic: bool = False,
                      three_5090_rank_train_step: bool = False) -> Any:
    import torch
    import torch.distributed as dist

    if os.environ.get("RESUM_ENABLE_GPU") != "1":
        raise RuntimeError("GPU execution is gated; set RESUM_ENABLE_GPU=1 explicitly")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if three_5090_rank_diagnostic and three_5090_rank_train_step:
        raise ValueError("Choose one three-rank execution mode")
    if three_5090_rank_train_step and os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,5":
        raise RuntimeError("Guarded train-step requires CUDA_VISIBLE_DEVICES=0,1,5")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    expected_ranks = 3 if (three_5090_rank_diagnostic or three_5090_rank_train_step) else 6
    if dist.get_world_size() != expected_ranks:
        raise RuntimeError(f"This feasibility probe requires exactly {expected_ranks} FSDP ranks")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable on this GPU")
    return torch.device("cuda", local_rank)


def _build_distributed(args: argparse.Namespace, *, with_optimizer: bool = True) -> tuple[Any, Any, Any]:
    import torch

    start = time.monotonic()
    policy = make_policy(Path(args.base), rank=args.rank, alpha=args.alpha,
                         attention_backend=args.attention_backend)
    policy.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if getattr(args, "group_checkpoint_four", False):
        from patches.resum_group_checkpoint_candidate import install_group_checkpoint
        install_group_checkpoint(policy.text_model)
    args.chunked_lora_delta_count = 0
    if getattr(args, "chunked_lora_delta", False):
        from patches.resum_lora_chunk_candidate import install_chunked_lora
        install_chunked_lora(policy, chunk_size=args.lora_delta_chunk_size)
        args.chunked_lora_delta_count = policy._chunked_lora_delta_count
    policy, mesh = init_fsdp2_policy(
        policy, Path(args.base),
        cpu_offload_first_layers=getattr(args, "fsdp_cpu_offload_first_layers", 0))
    optimizer = (torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad),
                                   lr=args.learning_rate) if with_optimizer else None)
    if torch.distributed.get_rank() == 0:
        print(json.dumps({"event": "model_loaded", "seconds": time.monotonic() - start,
                          "trainable_parameters": sum(p.numel() for p in policy.parameters() if p.requires_grad),
                          "lora_rank": args.rank, "lora_alpha": args.alpha,
                          "base": str(args.base), "dtype": "bfloat16",
                          "ranks": torch.distributed.get_world_size(),
                          "attention_backend": args.attention_backend}), flush=True)
    return policy, mesh, optimizer


def real_parity_config(base: Path) -> Any:
    """A checkpoint-shaped sliding layer 0 followed by full layer 5."""
    from transformers import AutoConfig
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    source = AutoConfig.from_pretrained(base).text_config
    if source.layer_types[:6] != ["sliding_attention"] * 5 + ["full_attention"]:
        raise ValueError("Expected Gemma 4 31B layer 0 sliding and layer 5 full")
    data = source.to_dict()
    data["num_hidden_layers"] = 2
    data["layer_types"] = ["sliding_attention", "full_attention"]
    full = source.per_layer_config[5]
    data["per_layer_config"] = {
        "1": {"head_dim": full.head_dim, "num_key_value_heads": full.num_key_value_heads}
    }
    data["use_cache"] = False
    return Gemma4TextConfig.from_dict(data)


def parity_metrics(candidate: Any, reference: Any) -> dict[str, float]:
    """Scale-free comparison; use float64 for accurate cosine near one."""
    import torch

    candidate = candidate.double()
    reference = reference.double()
    if not torch.isfinite(candidate).all() or not torch.isfinite(reference).all():
        raise RuntimeError("Nonfinite attention parity tensor")
    candidate_norm = candidate.norm().item()
    reference_norm = reference.norm().item()
    if min(candidate_norm, reference_norm) <= 0:
        raise RuntimeError("Zero attention parity tensor norm")
    diff = candidate - reference
    diff_norm = diff.norm().item()
    return {"relative_l2": diff_norm / reference_norm,
            "cosine": ((candidate_norm**2 + reference_norm**2 - diff_norm**2)
                       / (2 * candidate_norm * reference_norm)),
            "max_abs_diagnostic_only": diff.abs().max().item(),
            "reference_norm": reference_norm, "candidate_norm": candidate_norm}


def attention_parity_preflight(device: Any, base: Path = BASE) -> dict[str, Any]:
    """BF16 SDPA/Flex parity on actual Gemma 4 embed and text layers 0 and 5."""
    import torch
    from safetensors import safe_open
    from torch import nn
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, Gemma4TextRotaryEmbedding

    config = real_parity_config(base)
    index_path = base / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    generator = torch.Generator(device=device).manual_seed(314)
    ids = torch.randint(10, config.vocab_size - 10, (1, 1056),
                        device=device, generator=generator)
    cotangent = torch.randn((1, 1056, config.hidden_size), device=device,
                             dtype=torch.float32, generator=generator)

    def run(backend: str) -> dict[str, Any]:
        config._attn_implementation = backend
        with torch.device("meta"):
            model = Gemma4TextModel(config)
        loaded = {}
        for name, target in model.state_dict().items():
            source = "model.language_model." + name.replace("layers.1.", "layers.5.")
            file = weight_map.get(source)
            if file is None:
                raise KeyError(f"Missing parity checkpoint tensor {source}")
            with safe_open(base / file, framework="pt", device="cpu") as reader:
                value = reader.get_tensor(source)
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(f"Parity checkpoint shape differs for {name}")
            loaded[name] = value.to(device=device, dtype=torch.bfloat16)
            del value
        model.load_state_dict(loaded, strict=True, assign=True)
        del loaded
        model.embed_tokens.embed_scale = nn.Buffer(
            torch.tensor(math.sqrt(config.hidden_size), device=device), persistent=False
        )
        fresh_rotary = Gemma4TextRotaryEmbedding(config)
        for name, value in fresh_rotary.named_buffers():
            setattr(model.rotary_emb, name, nn.Buffer(value.to(device), persistent=False))
        if meta := [name for name, value in list(model.named_parameters()) + list(model.named_buffers())
                    if value.is_meta]:
            raise RuntimeError(f"Unloaded parity meta tensors: {meta}")
        for param in model.parameters():
            param.requires_grad_(False)
        for layer in model.layers:
            layer.self_attn.q_proj.weight.requires_grad_(True)
        layer_outputs = {}
        handles = [layer.register_forward_hook(
            lambda module, inputs, output, index=index: layer_outputs.__setitem__(
                index, output.detach().float().cpu()))
            for index, layer in enumerate(model.layers)]
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        start = time.monotonic()
        options = {"kernel_options": FLEX_KERNEL_OPTIONS} if backend == "flex_attention" else {}
        output = model(input_ids=ids, use_cache=False, **options).last_hidden_state
        (output.float() * cotangent).sum().backward()
        torch.cuda.synchronize(device)
        result = {"seconds": time.monotonic() - start,
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                  "final": output.detach().float().cpu(),
                  "layers": layer_outputs,
                  "q_gradients": {index: layer.self_attn.q_proj.weight.grad.detach().float().cpu()
                                  for index, layer in enumerate(model.layers)}}
        for handle in handles:
            handle.remove()
        del model, output
        torch.cuda.empty_cache()
        return result

    reference = run("sdpa")
    candidate = run("flex_attention")
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    result = {"event": "checkpoint_attention_parity", "rank": rank,
              "gpu": torch.cuda.get_device_name(device),
              "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "base": str(base), "base_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
              "dtype": "bfloat16", "sequence_tokens": 1056,
              "sliding_window": config.sliding_window,
              "layer_mapping": {"0": "checkpoint layer 0 sliding", "1": "checkpoint layer 5 full"},
              "flex_kernel_options": FLEX_KERNEL_OPTIONS,
              "sdpa_seconds": reference["seconds"], "flex_seconds": candidate["seconds"],
              "sdpa_peak_allocated_gib": reference["peak_allocated_gib"],
              "flex_peak_allocated_gib": candidate["peak_allocated_gib"],
              "final": parity_metrics(candidate["final"], reference["final"]),
              "layers": {str(i): parity_metrics(candidate["layers"][i], reference["layers"][i])
                         for i in (0, 1)},
              "q_gradients": {
                  str(i): parity_metrics(candidate["q_gradients"][i], reference["q_gradients"][i])
                  for i in (0, 1)},
              "relative_l2_limit": 0.05, "cosine_minimum": 0.995,
              "max_abs_is_diagnostic_only": True}
    print(json.dumps(result), flush=True)
    measurements = [result["final"], *result["layers"].values(), *result["q_gradients"].values()]
    if any(item["relative_l2"] > 0.05 or item["cosine"] < 0.995 for item in measurements):
        raise RuntimeError(f"Real-weight Flex/SDPA Gemma parity failed: {result}")
    return result


def gpu_parity_only(_: argparse.Namespace) -> None:
    """Bounded one-GPU numerical gate before the six-rank 31B probe."""
    import torch

    if os.environ.get("RESUM_ENABLE_GPU") != "1":
        raise RuntimeError("GPU execution is gated; set RESUM_ENABLE_GPU=1 explicitly")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16 CUDA GPU is required")
    torch.cuda.set_device(0)
    attention_parity_preflight(torch.device("cuda", 0), _.base)


def _probe_forward_gpu_headroom(device: Any, *, trim_cache: bool) -> dict[str, float]:
    """Measure the forward peak and the usable reservation before backward."""
    import torch

    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    if not trim_cache:
        return {"peak_reserved_gib": peak_reserved,
                "headroom_gib": total - peak_reserved}
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    current_reserved = torch.cuda.memory_reserved(device) / 2**30
    device_free = torch.cuda.mem_get_info(device)[0] / 2**30
    return {"peak_reserved_gib": peak_reserved,
            "current_reserved_gib": current_reserved,
            "device_free_gib": device_free,
            "headroom_gib": min(total - current_reserved, device_free)}


def _diagnostic_tightest_cgroup() -> tuple[Path, float] | None:
    """Find the finite cgroup-v2 limit that defines local headroom."""
    membership = next((line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
                       if line.startswith("0::")), None)
    if membership is None:
        return None
    root = Path("/sys/fs/cgroup")
    current = root / membership.lstrip("/")
    tightest = None
    while current.is_relative_to(root):
        limit_file, use_file = current / "memory.max", current / "memory.current"
        if limit_file.exists() and use_file.exists():
            limit = limit_file.read_text().strip()
            if limit != "max":
                headroom = (int(limit) - int(use_file.read_text())) / 2**30
                if tightest is None or headroom < tightest[1]:
                    tightest = (current, headroom)
        if current == root:
            break
        current = current.parent
    return tightest


def _diagnostic_cgroup_headroom_gib() -> float | None:
    """Return the tightest finite cgroup memory margin, if one exists."""
    tightest = _diagnostic_tightest_cgroup()
    return None if tightest is None else tightest[1]


def _diagnostic_reclaim_file_cache(requested_gib: float) -> dict[str, Any]:
    """One bounded cgroup-v2 file-cache reclaim attempt on rank zero."""
    tightest = _diagnostic_tightest_cgroup()
    if tightest is None:
        raise RuntimeError("File-cache reclaim requires a finite cgroup-v2 memory limit")
    cgroup = tightest[0]
    if not any(part.startswith("gemma-swe-resum-fsdp60-") and part.endswith(".service")
               for part in cgroup.parts):
        raise RuntimeError(f"File-cache reclaim target is outside the first60 service: {cgroup}")

    def snapshot() -> dict[str, float]:
        stats = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
        return {"current_gib": int((cgroup / "memory.current").read_text()) / 2**30,
                "file_gib": int(stats["file"]) / 2**30,
                "anon_gib": int(stats["anon"]) / 2**30,
                "clean_file_estimate_gib": max(0, int(stats["file"]) - int(stats["shmem"])
                                               - int(stats["file_dirty"])
                                               - int(stats["file_writeback"])) / 2**30,
                "headroom_gib": _diagnostic_cgroup_headroom_gib()}

    before = snapshot()
    request_bytes = min(int(requested_gib * 2**30),
                        int(before["clean_file_estimate_gib"] * 2**30))
    error = None
    if request_bytes:
        try:
            (cgroup / "memory.reclaim").write_text(f"{request_bytes} swappiness=0")
        except OSError as exc:
            # EAGAIN may mean partial progress; the post-write snapshot is authoritative.
            error = f"{type(exc).__name__}: {exc}"
    return {"target_cgroup": str(cgroup), "requested_gib": requested_gib,
            "attempted_gib": request_bytes / 2**30,
            "before": before, "after": snapshot(), "write_error": error}


def _diagnostic_collective_file_cache_reclaim(device: Any, requested_gib: float) -> None:
    """Synchronize ranks after rank zero's reclaim, including write failures."""
    import torch
    import torch.distributed as dist

    if dist.get_rank() == 0:
        try:
            result = _diagnostic_reclaim_file_cache(requested_gib)
        except Exception as exc:
            result = {"requested_gib": requested_gib,
                      "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps({"event": "first60_file_cache_reclaim", **result}), flush=True)
    dist.broadcast(torch.zeros(1, dtype=torch.int32, device=device), src=0)


def _diagnostic_collective_memory_guard(device: Any, *, min_cgroup_gib: float,
                                        min_system_gib: float, stage: str,
                                        gpu_headroom_gib: float = float("inf"),
                                        offloaded_layers: int = 48) -> dict[str, float]:
    """All ranks agree whether a bounded offload run has memory headroom."""
    import torch
    import torch.distributed as dist

    cgroup = _diagnostic_cgroup_headroom_gib()
    system = host_available_gib()
    margins = torch.tensor([cgroup if cgroup is not None else -1.0, system,
                            gpu_headroom_gib], dtype=torch.float64, device=device)
    dist.all_reduce(margins, op=dist.ReduceOp.MIN)
    result = {"event": f"fsdp{offloaded_layers}_host_guard", "stage": stage,
              "rank": dist.get_rank(),
              "local_cgroup_headroom_gib": cgroup,
              "minimum_cgroup_headroom_gib": margins[0].item(),
              "local_system_available_gib": system,
              "minimum_system_available_gib": margins[1].item(),
              "minimum_gpu_headroom_gib": margins[2].item(),
              "required_cgroup_headroom_gib": min_cgroup_gib,
              "required_system_available_gib": min_system_gib}
    print(json.dumps(result), flush=True)
    if (margins[0].item() < min_cgroup_gib or margins[1].item() < min_system_gib
            or margins[2].item() < 1):
        raise RuntimeError(f"Collective {offloaded_layers}-layer {stage} host guard failed: {result}")
    return result


def gpu_probe(args: argparse.Namespace) -> None:
    """Full-context synthetic gradient/memory probe; never an RL result."""
    import torch
    import torch.distributed as dist

    if args.group_checkpoint_four and (args.rank != 32 or args.alpha != 64):
        raise ValueError("group checkpoint probe requires rank 32 and alpha 64")
    if args.chunked_lora_delta and (args.rank != 32 or args.alpha != 64):
        raise ValueError("chunked LoRA probe requires rank 32 and alpha 64")
    group_helper_sha = (_file_sha256(GROUP_CHECKPOINT_HELPER)
                        if args.group_checkpoint_four else None)
    chunked_lora_sha = (_file_sha256(CHUNKED_LORA_HELPER)
                        if args.chunked_lora_delta else None)
    three_5090_rank_diagnostic = getattr(args, "three_5090_rank_diagnostic", False)
    if three_5090_rank_diagnostic:
        if not args.memory_diagnostic or args.rank != 32 or args.alpha != 64:
            raise ValueError("three-5090-rank diagnostic requires --memory-diagnostic, rank 32, and alpha 64")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,5":
            raise ValueError("three-5090-rank diagnostic requires CUDA_VISIBLE_DEVICES=0,1,5")
    unpinned_cpu_offload = getattr(args, "unpinned_cpu_offload", False)
    if args.fsdp_cpu_offload_first_layers and not args.memory_diagnostic:
        raise ValueError("FSDP parameter CPU offload requires --memory-diagnostic")
    lengths = tuple(int(item) for item in args.probe_lengths.split(","))
    if lengths not in ((8192,), (32768,), (8192, 32768)):
        raise ValueError("probe lengths must be 8192, 32768, or 8192,32768")
    adapter_export_diagnostic = (
        three_5090_rank_diagnostic and args.memory_diagnostic and lengths == (32768,)
        and args.rank == 32 and args.alpha == 64
        and args.fsdp_cpu_offload_first_layers == 60
        and args.chunked_lora_delta and args.lora_delta_chunk_size == 1024
        and unpinned_cpu_offload and args.trim_cache_before_backward
        and args.attention_backend == "flex_attention" and args.chunk_size == 128
        and args.selected_tokens == 256 and not args.group_checkpoint_four
        and args.min_host_available_gib == 32 and args.reclaim_file_cache_gib == 0
    )
    if args.memory_diagnostic and (lengths not in ((8192,), (32768,))
                                   or (args.output is not None and not adapter_export_diagnostic)):
        raise ValueError("memory diagnostic requires one isolated length; adapter export "
                         "requires the proven three-5090-rank 32768 configuration")
    trim_cache = getattr(args, "trim_cache_before_backward", False)
    if trim_cache and (not args.memory_diagnostic or lengths != (32768,)):
        raise ValueError("allocator trim requires an isolated 32768 memory diagnostic")
    reclaim_gib = getattr(args, "reclaim_file_cache_gib", 0.0)
    if (not math.isfinite(reclaim_gib) or reclaim_gib < 0 or reclaim_gib > 56
            or (reclaim_gib and (not args.memory_diagnostic or lengths != (32768,)
                                 or args.fsdp_cpu_offload_first_layers != 60))):
        raise ValueError("file-cache reclaim requires first60 isolated 32768 diagnostic and 0-56 GiB")
    if unpinned_cpu_offload and not args.memory_diagnostic:
        raise ValueError("unpinned CPU offload requires --memory-diagnostic")
    if lengths == (32768,) and not args.memory_diagnostic:
        raise ValueError("isolated 32768 probe requires --memory-diagnostic")
    if args.memory_diagnostic and args.min_host_available_gib < 32:
        raise ValueError("memory diagnostic requires at least 32 GiB host reserve")
    extra_host_gib = 128 if lengths == (32768,) else 32
    if (three_5090_rank_diagnostic and args.fsdp_cpu_offload_first_layers == 60
            and lengths == (32768,)):
        extra_host_gib = 64
    if args.memory_diagnostic and host_available_gib() < args.min_host_available_gib + extra_host_gib:
        raise RuntimeError(f"Less than {extra_host_gib} GiB extra host headroom "
                           f"before the {lengths[0] // 1024}k diagnostic")
    if args.selected_tokens < 1 or args.selected_tokens >= min(lengths):
        raise ValueError("selected_tokens must fit within each probe sequence")
    device = _init_distributed(three_5090_rank_diagnostic=three_5090_rank_diagnostic)
    if args.attention_backend == "flex_attention":
        attention_parity_preflight(device, Path(args.base))
        dist.barrier()
    policy, _, optimizer = _build_distributed(args)
    if reclaim_gib:
        _diagnostic_collective_file_cache_reclaim(device, reclaim_gib)
    if args.fsdp_cpu_offload_first_layers in (48, 60):
        # Six ranks saved 126.017 GiB of forward tensors in the prior 32k run.
        # Three-rank first60 diagnostics budget 64 GiB for the expected ~63 GiB.
        # Require a finite cgroup limit with activation allowance and 16 GiB slack.
        _diagnostic_collective_memory_guard(
            device, min_cgroup_gib=extra_host_gib + 16,
            min_system_gib=args.min_host_available_gib + extra_host_gib,
            stage="pre_forward", offloaded_layers=args.fsdp_cpu_offload_first_layers)
    for length in lengths:
        dist.barrier()
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(991)
        ids = torch.randint(10, policy.config.vocab_size - 10, (length,), device=device)
        ids[0] = 2
        positions = torch.arange(length - args.selected_tokens, length, device=device)
        torch.cuda.synchronize(device)
        start = time.monotonic()
        activation_offload = True
        host_before_forward = host_available_gib() if args.memory_diagnostic else None
        stats = {} if args.memory_diagnostic else None
        offload = (measured_save_on_cpu(stats, min_host_available_gib=args.min_host_available_gib,
                                        pin_memory=not unpinned_cpu_offload)
                   if stats is not None else torch.autograd.graph.save_on_cpu(pin_memory=True))
        with offload:
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            model_saved_bytes = stats["cuda_bytes"] if stats is not None else None
            new = selected_logprobs(hidden, policy.lm_head, ids, positions,
                                    chunk_size=args.chunk_size,
                                    softcap=policy.config.final_logit_softcapping)
        torch.cuda.synchronize(device)
        forward_seconds = time.monotonic() - start
        host_after_forward = host_available_gib() if args.memory_diagnostic else None
        gpu_memory = (_probe_forward_gpu_headroom(device, trim_cache=trim_cache)
                      if args.memory_diagnostic else None)
        forward_peak_reserved_gib = gpu_memory["peak_reserved_gib"] if gpu_memory else None
        forward_gpu_headroom_gib = gpu_memory["headroom_gib"] if gpu_memory else None
        if args.memory_diagnostic:
            print(json.dumps({"event": "memory_diagnostic_stage", "stage": "forward",
                              "rank": dist.get_rank(), "sequence_tokens": length,
                              "group_checkpoint_four": args.group_checkpoint_four,
                              "chunked_lora_delta": args.chunked_lora_delta,
                              "chunked_lora_delta_count": args.chunked_lora_delta_count,
                              "lora_delta_chunk_size": (args.lora_delta_chunk_size
                                                        if args.chunked_lora_delta else None),
                              "chunked_lora_helper_sha256": chunked_lora_sha,
                              "cpu_offload_pinned": not unpinned_cpu_offload,
                              "saved_tensor_gib": stats["cuda_bytes"] / 2**30,
                              "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                              "peak_reserved_gib": forward_peak_reserved_gib,
                              **({"allocator_cache_trimmed": True,
                                  "current_reserved_gib": gpu_memory["current_reserved_gib"],
                                  "device_free_gib": gpu_memory["device_free_gib"]}
                                 if trim_cache else {}),
                              "host_available_gib": host_after_forward}), flush=True)
        if args.fsdp_cpu_offload_first_layers in (48, 60):
            _diagnostic_collective_memory_guard(
                device, min_cgroup_gib=16,
                min_system_gib=args.min_host_available_gib,
                gpu_headroom_gib=forward_gpu_headroom_gib, stage="pre_backward",
                offloaded_layers=args.fsdp_cpu_offload_first_layers)
        if args.memory_diagnostic and length == 32768 and host_after_forward < args.min_host_available_gib:
            raise RuntimeError("32k forward exhausted host available reserve")
        if args.memory_diagnostic and forward_gpu_headroom_gib < 1:
            reason = ("GPU headroom after allocator trim" if trim_cache
                      else "reserved-memory GPU headroom")
            raise RuntimeError(f"{length // 1024}k forward left under 1 GiB {reason}")
        loss = clipped_grpo_loss(new, new.detach(), 1.0, clip_epsilon=0.2) / len(positions)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite synthetic loss")
        start = time.monotonic()
        loss.backward()
        torch.cuda.synchronize(device)
        backward_seconds = time.monotonic() - start
        backward_gpu_headroom_gib = (
            torch.cuda.get_device_properties(device).total_memory / 2**30
            - torch.cuda.max_memory_reserved(device) / 2**30
            if args.memory_diagnostic else None)
        if args.memory_diagnostic:
            print(json.dumps({"event": "memory_diagnostic_stage", "stage": "backward",
                              "rank": dist.get_rank(), "sequence_tokens": length,
                              "group_checkpoint_four": args.group_checkpoint_four,
                              "chunked_lora_delta": args.chunked_lora_delta,
                              "chunked_lora_delta_count": args.chunked_lora_delta_count,
                              "lora_delta_chunk_size": (args.lora_delta_chunk_size
                                                        if args.chunked_lora_delta else None),
                              "chunked_lora_helper_sha256": chunked_lora_sha,
                              "cpu_offload_pinned": not unpinned_cpu_offload,
                              "saved_tensor_gib": stats["cuda_bytes"] / 2**30,
                              "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                              "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                              "host_available_gib": host_available_gib()}), flush=True)
        if args.memory_diagnostic and length == 32768 and host_available_gib() < args.min_host_available_gib:
            raise RuntimeError("32k backward exhausted host available reserve")
        if args.memory_diagnostic and backward_gpu_headroom_gib < 1:
            raise RuntimeError(f"{length // 1024}k backward left under 1 GiB "
                               "reserved-memory GPU headroom")
        local_square = torch.zeros((), dtype=torch.float32, device=device)
        for param in policy.parameters():
            if param.requires_grad and param.grad is not None:
                local = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
                local_square += local.float().square().sum().to(device)
        dist.all_reduce(local_square, op=dist.ReduceOp.SUM)
        grad_norm = local_square.sqrt()
        if not torch.isfinite(grad_norm) or grad_norm.item() == 0:
            raise RuntimeError("No finite, nonzero LoRA gradient")
        optimizer.step()
        dist.barrier()
        record = {"event": "infrastructure_probe", "sequence_tokens": length,
                  "selected_loss_tokens": len(positions), "rank": dist.get_rank(),
                  "group_checkpoint_four": args.group_checkpoint_four,
                  "group_checkpoint_helper_sha256": group_helper_sha,
                  "chunked_lora_delta": args.chunked_lora_delta,
                  "chunked_lora_delta_count": args.chunked_lora_delta_count,
                  "lora_delta_chunk_size": (args.lora_delta_chunk_size
                                            if args.chunked_lora_delta else None),
                  "chunked_lora_helper_sha256": chunked_lora_sha,
                  "activation_offload_to_cpu": activation_offload,
                  "cpu_offload_pinned": not unpinned_cpu_offload,
                  "forward_seconds": forward_seconds, "backward_seconds": backward_seconds,
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                  "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                  "loss": loss.item(), "lora_grad_norm_global": grad_norm.item(),
                  "synthetic": True, "rl_success": False}
        print(json.dumps(record), flush=True)
        if stats is not None:
            saved = torch.tensor(stats["cuda_bytes"], dtype=torch.float64, device=device)
            dist.all_reduce(saved, op=dist.ReduceOp.SUM)
            top = sorted(stats["shapes"].items(), key=lambda item: item[1], reverse=True)[:12]
            print(json.dumps({
                "event": f"full_model_{length // 1024}k_saved_tensor_diagnostic",
                "rank": dist.get_rank(),
                "sequence_tokens": length, "selected_loss_tokens": len(positions),
                "group_checkpoint_four": args.group_checkpoint_four,
                "group_checkpoint_helper_sha256": group_helper_sha,
                "chunked_lora_delta": args.chunked_lora_delta,
                "chunked_lora_delta_count": args.chunked_lora_delta_count,
                "lora_delta_chunk_size": (args.lora_delta_chunk_size
                                          if args.chunked_lora_delta else None),
                "chunked_lora_helper_sha256": chunked_lora_sha,
                "cpu_offload_pinned": not unpinned_cpu_offload,
                "lora_rank": args.rank, "lora_alpha": args.alpha,
                "local_saved_tensor_count": stats["cuda_tensors"],
                "local_saved_tensor_gib": stats["cuda_bytes"] / 2**30,
                "local_model_saved_tensor_gib": model_saved_bytes / 2**30,
                "local_head_saved_tensor_gib": (stats["cuda_bytes"] - model_saved_bytes) / 2**30,
                f"global_{dist.get_world_size()}_rank_saved_tensor_gib": saved.item() / 2**30,
                **({"linear_32k_projection_gib": saved.item() * 4 / 2**30,
                    "projection_note": "Fourfold token scaling is a diagnostic estimate, not a fit claim"}
                   if length == 8192 else {}),
                "top_local_saved_shapes_gib": [
                    {"shape": shape, "dtype": dtype, "gib": size / 2**30}
                    for (shape, dtype), size in top],
                "host_available_before_forward_gib": host_before_forward,
                "host_available_after_forward_gib": host_after_forward,
                "host_available_after_backward_gib": host_available_gib(),
                "host_low_watermark_gib": stats["lowest_host_available_gib"],
                "min_host_available_gib": args.min_host_available_gib,
                "peak_allocated_gib": record["peak_allocated_gib"],
                "peak_reserved_gib": record["peak_reserved_gib"],
                **({"forward_peak_reserved_gib": forward_peak_reserved_gib,
                    **({"forward_gpu_reserved_headroom_gib": forward_gpu_headroom_gib}
                       if not trim_cache else {}),
                    **({"forward_gpu_trimmed_headroom_gib": forward_gpu_headroom_gib,
                        "forward_gpu_current_reserved_gib": gpu_memory["current_reserved_gib"],
                        "forward_gpu_device_free_gib": gpu_memory["device_free_gib"]}
                       if trim_cache else {}),
                    "backward_gpu_reserved_headroom_gib": backward_gpu_headroom_gib}
                   if length == 32768 else {}),
                "minimum_gpu_reserved_headroom_gib": 1.0,
                "forward_seconds": forward_seconds, "backward_seconds": backward_seconds,
                "synthetic": True, "rl_success": False,
            }), flush=True)
        del ids, positions, hidden, new, loss, local, local_square, grad_norm
    if args.output:
        digest = save_adapter(policy, Path(args.output), rank=args.rank,
                              alpha=args.alpha, base=Path(args.base))
        _prepare_adapter_reload(optimizer, device)
        reloaded = verify_adapter_reload(policy, Path(args.output), rank=dist.get_rank())
        if not reloaded:
            raise RuntimeError("Adapter export/reload changed the probe output")
        print(json.dumps({"event": "adapter_export", "rank": dist.get_rank(),
                          "sha256": digest, "reload_equal": reloaded,
                          "synthetic": True}), flush=True)
    dist.destroy_process_group()


def _validate_train_memory_flags(args: argparse.Namespace) -> bool:
    """Require the first60 32k controls as one explicit opt-in bundle."""
    enabled = any((args.three_5090_rank_train_step, args.fsdp_cpu_offload_first_layers,
                   args.chunked_lora_delta, args.unpinned_cpu_offload,
                   args.trim_cache_before_backward))
    if not enabled:
        return False
    if not (args.three_5090_rank_train_step and args.fsdp_cpu_offload_first_layers == 60
            and args.chunked_lora_delta
            and args.unpinned_cpu_offload and args.trim_cache_before_backward):
        raise ValueError("Guarded train-step requires the three-rank flag and all four 32k memory controls")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,5":
        raise ValueError("Guarded train-step requires CUDA_VISIBLE_DEVICES=0,1,5")
    if (args.rank, args.alpha, args.lora_delta_chunk_size, args.chunk_size) != (32, 64, 1024, 128):
        raise ValueError("Guarded train-step requires rank32/alpha64 and 1024/128 chunks")
    if args.attention_backend != "flex_attention":
        raise ValueError("Guarded train-step requires the Flex attention backend")
    if args.min_host_available_gib != 32 or args.min_gpu_headroom_gib != 1:
        raise ValueError("Guarded train-step requires 32 GiB system and 1 GiB GPU reserves")
    return True


def _train_collective_memory_guard(device: Any, *, cgroup_required_gib: float,
                                   system_required_gib: float,
                                   gpu_headroom_gib: float, gpu_required_gib: float,
                                   stage: str) -> dict[str, float]:
    """Vote separately on finite cgroup, system, and current GPU margins."""
    import torch
    import torch.distributed as dist

    cgroup = _diagnostic_cgroup_headroom_gib()
    system = host_available_gib()
    values = torch.tensor([cgroup if cgroup is not None else -1.0,
                           system, gpu_headroom_gib], dtype=torch.float64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.MIN)
    result = {"local_cgroup_headroom_gib": cgroup,
              "minimum_cgroup_headroom_gib": values[0].item(),
              "local_system_available_gib": system,
              "minimum_system_available_gib": values[1].item(),
              "local_gpu_headroom_gib": gpu_headroom_gib,
              "minimum_gpu_headroom_gib": values[2].item(),
              "required_cgroup_headroom_gib": cgroup_required_gib,
              "required_system_available_gib": system_required_gib,
              "required_gpu_headroom_gib": gpu_required_gib}
    if (values[0].item() < cgroup_required_gib or
            values[1].item() < system_required_gib or
            values[2].item() < gpu_required_gib):
        raise RuntimeError(f"Collective {stage} memory guard failed: {result}")
    return result


def _train_collective_finite_loss(loss: Any, device: Any) -> None:
    """Stop every rank before FSDP backward if any rank has a nonfinite loss."""
    import torch
    import torch.distributed as dist

    finite = torch.isfinite(loss).to(dtype=torch.int32, device=device)
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if finite.item() == 0:
        raise RuntimeError("Collective pre-backward finite-loss guard failed")


def _train_task_group_metadata(rollouts: list[Rollout], *, diagnostic: bool) -> dict[str, Any]:
    task_groups = len({rollout.task_id for rollout in rollouts})
    if diagnostic:
        if len(rollouts) != 4 or task_groups != 1:
            raise ValueError("One-task diagnostic requires exactly four original rollouts from one task")
        observed_compactions = sum(max(segment.resum_segment_index for segment in rollout.segments)
                                   for rollout in rollouts)
        return {"task_groups": 1, "diagnostic_only": True,
                "discard_adapter_after_smoke": True, "full_update_restart_from_base": True,
                "compaction_count": observed_compactions,
                "segmented_resum_validation": ("compaction_exercised" if observed_compactions
                                               else "not_exercised")}
    if task_groups != 4:
        raise ValueError("The smoke update requires four task groups")
    return {"task_groups": task_groups, "diagnostic_only": False}


def allowed_train_step_tasks() -> set[str]:
    splits = json.loads((ROOT / "benchmarks/resum_task_splits.json").read_text())
    allowed = {x["instance_id"] for x in splits["training_smoke"]}
    extension = [x for x in splits["training"]
                 if x["instance_id"] == "rich_4079" and x["task_number"] == 129]
    if len(extension) == 1 and not any(x["instance_id"] == "rich_4079"
                                       for x in splits["validation"]):
        allowed.add("rich_4079")
    return allowed


def parity_only_three_5090(args: argparse.Namespace) -> None:
    """Audit frozen base-policy rollouts on three FSDP ranks without an update."""
    import torch.distributed as dist

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,5":
        raise ValueError("Parity-only diagnostic requires CUDA_VISIBLE_DEVICES=0,1,5")
    if (args.rank, args.alpha, args.chunk_size) != (32, 64, 128):
        raise ValueError("Parity-only diagnostic requires rank32/alpha64 and chunk size 128")
    if args.policy_version != "base":
        raise ValueError("Parity-only diagnostic supports only frozen base-policy rollouts")
    if (not math.isfinite(args.parity_mean_tolerance) or args.parity_mean_tolerance < 0 or
            not math.isfinite(args.parity_max_tolerance) or args.parity_max_tolerance < 0):
        raise ValueError("Parity tolerances must be finite and nonnegative")
    rollouts = load_rollouts(Path(args.rollouts), expected_group_size=4,
                            expected_policy_version="base")
    if len(rollouts) != 4 or len({rollout.task_id for rollout in rollouts}) != 1:
        raise ValueError("Parity-only diagnostic requires one four-rollout task group")
    segments = [segment for rollout in rollouts for segment in rollout.segments]
    if len(segments) > 256 or any(len(segment.input_ids) > 32768 for segment in segments):
        raise ValueError("Parity-only diagnostic permits at most 256 segments of 32768 tokens")
    require_base_checkpoint(rollouts, Path(args.base))
    if host_available_gib() < 96:
        raise RuntimeError("Parity-only diagnostic requires 96 GiB available host memory")
    device = _init_distributed(three_5090_rank_diagnostic=True)
    try:
        policy, _, _ = _build_distributed(args, with_optimizer=False)
        gpu = _probe_forward_gpu_headroom(device, trim_cache=True)
        # Long SDPA forwards can materialize dense sliding masks; reserve more
        # device memory before entering the first FSDP forward.
        gpu_reserve_gib = (8 if args.attention_backend == "sdpa" and
                           max(len(segment.input_ids) for segment in segments) >= 16384 else 1)
        _train_collective_memory_guard(
            device, cgroup_required_gib=80, system_required_gib=96,
            gpu_headroom_gib=gpu["headroom_gib"], gpu_required_gib=gpu_reserve_gib,
            stage="parity_pre_forward")
        parity = audit_old_logprobs(policy, rollouts, device=device,
                                    chunk_size=args.chunk_size,
                                    mean_limit=args.parity_mean_tolerance,
                                    max_limit=args.parity_max_tolerance)
        if dist.get_rank() == 0:
            print(json.dumps({"event": "parity_only_summary", "attention_backend": args.attention_backend,
                              **parity}), flush=True)
    finally:
        dist.destroy_process_group()


def train_step(args: argparse.Namespace) -> None:
    """One update from four independent rollouts per task; external collection required."""
    import torch
    import torch.distributed as dist

    guarded_memory = _validate_train_memory_flags(args)
    rollouts = load_rollouts(Path(args.rollouts), expected_group_size=4,
                            expected_policy_version=args.policy_version)
    diagnostic = args.diagnostic_one_task_group
    task_group_metadata = _train_task_group_metadata(rollouts, diagnostic=diagnostic)
    if diagnostic and (args.policy_version != "base" or args.resume is not None):
        raise ValueError("One-task diagnostic must start from the base policy without --resume")
    if not {r.task_id for r in rollouts} <= allowed_train_step_tasks():
        raise ValueError("Training update contains a task outside the frozen smoke or #129 training task")
    actual_base_sha256 = require_base_checkpoint(rollouts, Path(args.base))
    advantages = rollout_advantages(rollouts)
    if not any(value != 0 for value in advantages.values()):
        raise ValueError("No mixed-reward group; this batch gives no relative learning signal")
    if guarded_memory and any(len(segment.input_ids) > 32768
                              for rollout in rollouts for segment in rollout.segments):
        raise ValueError("Guarded train-step permits at most 32768 tokens per segment")
    device = _init_distributed(three_5090_rank_train_step=guarded_memory)
    policy, _, optimizer = _build_distributed(args)
    if args.resume:
        metadata = json.loads((args.resume / "training_state.json").read_text())
        if metadata.get("diagnostic_only"):
            raise ValueError("Diagnostic smoke adapter must be discarded; restart the full update from base")
        if metadata["policy_version"] != args.policy_version:
            raise ValueError("Rollout policy_version does not match the resumed adapter")
        if rollouts[0].policy_checkpoint != metadata["adapter_sha256"]:
            raise ValueError("Rollout checkpoint ID does not match the resumed adapter checksum")
        verify_adapter_manifest(args.resume, metadata["adapter_sha256"])
        load_adapter(policy, args.resume)
        state_path = args.resume / f"optimizer-rank{dist.get_rank()}.pt"
        optimizer.load_state_dict(torch.load(state_path, map_location=("cpu" if guarded_memory else device),
                                             weights_only=True))
    elif args.policy_version != "base":
        raise ValueError("A non-base policy update requires --resume")
    if args.output is None or args.next_policy_version is None:
        raise ValueError("train-step requires --output and --next-policy-version")
    parity = audit_old_logprobs(policy, rollouts, device=device,
                                chunk_size=args.chunk_size,
                                mean_limit=args.parity_mean_tolerance,
                                max_limit=args.parity_max_tolerance)
    if dist.get_rank() == 0:
        print(json.dumps({"event": "pre_update_logprob_parity", **parity}), flush=True)
    before = hashlib.sha256()
    for name, value in sorted(adapter_state(policy).items()):
        before.update(name.encode())
        before.update(value.contiguous().numpy().tobytes())
    optimizer.zero_grad(set_to_none=True)
    start = time.monotonic()
    losses = []
    segment_peaks = []
    source_hashes = ({"trainer_sha256": _file_sha256(Path(__file__)),
                      "chunked_lora_helper_sha256": _file_sha256(CHUNKED_LORA_HELPER),
                      "train_guard_patch_sha256": _file_sha256(
                          ROOT / "benchmarks/patches/resum_train_step_3x5090_candidate.patch")}
                     if guarded_memory else None)
    action_denominators, compaction_count = compaction_denominators(rollouts)
    call_count = sum(len(r.segments) for r in rollouts)
    train_rollouts = ([r for r in rollouts if advantages[(r.task_id, r.rollout_id)] != 0]
                      if args.skip_zero_advantage_segments else rollouts)
    trained_call_count = sum(len(r.segments) for r in train_rollouts)
    schedule = segment_schedule(train_rollouts, advantages, rank=dist.get_rank(),
                                world_size=dist.get_world_size(),
                                shortest_padding=args.skip_zero_advantage_segments)
    for rollout, segment, advantage, is_real in schedule:
        compaction_key = (rollout.task_id, rollout.rollout_id, segment.resum_segment_index)
        if guarded_memory:
            torch.cuda.reset_peak_memory_stats(device)
            pre = _probe_forward_gpu_headroom(device, trim_cache=True)
            _train_collective_memory_guard(
                device, cgroup_required_gib=80, system_required_gib=96,
                gpu_headroom_gib=pre["headroom_gib"],
                gpu_required_gib=args.min_gpu_headroom_gib, stage="pre_forward")
        with torch.autograd.graph.save_on_cpu(pin_memory=not guarded_memory):
            loss = segment_loss(policy, segment, advantage,
                                compaction_action_count=action_denominators[compaction_key],
                                compaction_count=compaction_count, chunk_size=args.chunk_size,
                                clip_epsilon=args.clip_epsilon, device=device)
        if guarded_memory:
            _train_collective_finite_loss(loss, device)
        elif not torch.isfinite(loss):
            raise RuntimeError("Nonfinite GRPO loss")
        if guarded_memory:
            torch.cuda.synchronize(device)
            forward = _probe_forward_gpu_headroom(device, trim_cache=True)
            forward_guard = _train_collective_memory_guard(
                device, cgroup_required_gib=16, system_required_gib=32,
                gpu_headroom_gib=forward["headroom_gib"],
                gpu_required_gib=args.min_gpu_headroom_gib, stage="pre_backward")
        # FSDP averages across ranks. Multiplying by world_size makes each
        # independent segment contribute once to the global segment mean.
        (loss * dist.get_world_size()).backward()
        if guarded_memory:
            torch.cuda.synchronize(device)
            backward = _probe_forward_gpu_headroom(device, trim_cache=True)
            peak_reserved = backward["peak_reserved_gib"]
            backward_guard = _train_collective_memory_guard(
                device, cgroup_required_gib=16, system_required_gib=32,
                gpu_headroom_gib=backward["headroom_gib"],
                gpu_required_gib=args.min_gpu_headroom_gib, stage="post_backward")
            memory = {"rank": dist.get_rank(), "task_id": rollout.task_id,
                      "rollout_id": rollout.rollout_id,
                      "segment_index": segment.resum_segment_index,
                      "tokens": len(segment.input_ids), "is_real": is_real,
                      "forward_peak_reserved_gib": forward["peak_reserved_gib"],
                      "forward_trimmed_reserved_gib": forward["current_reserved_gib"],
                      "forward_device_free_gib": forward["device_free_gib"],
                      "backward_trimmed_reserved_gib": backward["current_reserved_gib"],
                      "backward_device_free_gib": backward["device_free_gib"],
                      "forward_guard": forward_guard, "backward_guard": backward_guard,
                      "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                      "peak_reserved_gib": peak_reserved}
            segment_peaks.append(memory)
            print(json.dumps({"event": "train_segment_memory", **memory}), flush=True)
        if is_real:
            losses.append(loss.detach().item())
    if guarded_memory:
        local_square_cpu = torch.zeros((), dtype=torch.float32)
        for param in policy.parameters():
            if param.requires_grad and param.grad is not None:
                local = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
                local_square_cpu += local.float().square().sum().to("cpu")
        local_square = local_square_cpu.to(device)
    else:
        local_square = sum((param.grad.to_local().float().square().sum()
                            if hasattr(param.grad, "to_local") else param.grad.float().square().sum())
                           for param in policy.parameters() if param.requires_grad and param.grad is not None)
    dist.all_reduce(local_square, op=dist.ReduceOp.SUM)
    gradient_norm = local_square.sqrt()
    if not torch.isfinite(gradient_norm) or gradient_norm.item() == 0:
        raise RuntimeError("No finite, nonzero LoRA gradient before optimizer step")
    clip_scale = min(1.0, args.max_grad_norm / (gradient_norm.item() + 1e-6))
    if clip_scale < 1.0:
        for param in policy.parameters():
            if param.requires_grad and param.grad is not None:
                param.grad.mul_(clip_scale)
    optimizer.step()
    dist.barrier()
    digest = save_adapter(policy, Path(args.output), rank=args.rank,
                          alpha=args.alpha, base=Path(args.base))
    if digest == before.hexdigest():
        raise RuntimeError("Optimizer step did not change adapter weights")
    torch.save(optimizer.state_dict(), args.output / f"optimizer-rank{dist.get_rank()}.pt")
    all_segment_peaks = None
    if guarded_memory:
        all_segment_peaks = [None] * dist.get_world_size()
        dist.all_gather_object(all_segment_peaks, segment_peaks)
    if dist.get_rank() == 0:
        (args.output / "training_state.json").write_text(json.dumps({
            "policy_version": args.next_policy_version,
            "source_policy_version": args.policy_version,
            "adapter_sha256": digest,
            "optimizer": "AdamW", "world_size": dist.get_world_size(),
            "base_model": "gemma-4-31b-it", "base_precision": "bf16",
            "base_checkpoint_sha256": actual_base_sha256,
            "rank": args.rank, "alpha": args.alpha,
            **task_group_metadata,
            "original_call_count": call_count,
            "trained_call_count": trained_call_count,
            "skipped_zero_advantage_call_count": call_count - trained_call_count,
            "skip_zero_advantage_segments": args.skip_zero_advantage_segments,
            **({"memory_configuration": {
                "three_5090_rank_train_step": True,
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "pre_forward_required_cgroup_headroom_gib": 80,
                "pre_forward_required_system_available_gib": 96,
                "pre_backward_required_cgroup_headroom_gib": 16,
                "pre_backward_required_system_available_gib": 32,
                "post_backward_required_cgroup_headroom_gib": 16,
                "post_backward_required_system_available_gib": 32,
                "fsdp_cpu_offload_first_layers": 60,
                "fsdp_cpu_offload_pin_memory": False,
                "chunked_lora_delta": True,
                "lora_delta_chunk_size": 1024,
                "activation_offload_pin_memory": False,
                "trim_cache_before_backward": True,
                "min_host_available_gib": args.min_host_available_gib,
                "min_gpu_headroom_gib": args.min_gpu_headroom_gib,
                "source_hashes": source_hashes,
                "segment_peaks_by_rank": all_segment_peaks,
            }} if guarded_memory else {}),
        }, indent=2) + "\n")
    dist.barrier()
    grad_norm_before_clip = gradient_norm.item()
    del loss, local_square, gradient_norm
    _prepare_adapter_reload(optimizer, device)
    if not verify_adapter_reload(policy, Path(args.output), rank=dist.get_rank()):
        raise RuntimeError("Adapter export/reload changed the output")
    if args.capture_post_update_hf:
        from resum_adapter_parity import training_segment_capture, write_hf_capture

        capture_ids, capture_positions, capture_source = training_segment_capture(rollouts)
        write_hf_capture(policy, base=Path(args.base), adapter=Path(args.output),
                         input_ids=capture_ids, positions=capture_positions,
                         output=args.output / "hf_post_update_capture.json",
                         source=capture_source, distributed=True,
                         known_base_sha256=actual_base_sha256)
    print(json.dumps({"event": ("diagnostic_grpo_update" if diagnostic else "real_grpo_update"),
                      "rank": dist.get_rank(),
                      "policy_version": args.policy_version, **task_group_metadata,
                      "rollouts": len(rollouts), "segments": len(losses),
                      "global_calls": call_count, "trained_calls": trained_call_count,
                      "skipped_zero_advantage_calls": call_count - trained_call_count,
                      "compaction_segments": compaction_count,
                      "action_tokens": sum(r.action_count for r in rollouts),
                      "grad_norm_before_clip": grad_norm_before_clip,
                      "grad_clip_scale": clip_scale, "logprob_parity": parity,
                      "loss_sum": sum(losses), "seconds": time.monotonic() - start,
                      "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                      "adapter_sha256": digest}), flush=True)
    dist.destroy_process_group()


def inspect_input(args: argparse.Namespace) -> None:
    rollouts = load_rollouts(Path(args.rollouts), expected_group_size=args.group_size,
                            expected_policy_version=args.policy_version)
    advantages = rollout_advantages(rollouts)
    print(json.dumps({
        "rollouts": len(rollouts), "task_groups": len({r.task_id for r in rollouts}),
        "segments": sum(len(r.segments) for r in rollouts),
        "action_tokens": sum(r.action_count for r in rollouts),
        "policy_version": rollouts[0].policy_version,
        "informative_groups": len({r.task_id for r in rollouts if advantages[(r.task_id, r.rollout_id)] != 0}),
    }, indent=2))


def prepare_rollouts(args: argparse.Namespace) -> None:
    """Join exact vLLM call captures to one held-out grader reward per rollout."""
    records = []
    for run_dir in args.run_dirs:
        result = json.loads((run_dir / "result.json").read_text())
        if result.get("status") != "complete" or not isinstance(
                result.get("verification", {}).get("resolved"), bool):
            raise ValueError(f"No completed held-out grader result in {run_dir}")
        calls = [json.loads(line) for line in (run_dir / "training_calls.jsonl").read_text().splitlines()]
        if not calls:
            raise ValueError(f"No captured model calls in {run_dir}")
        if len({(c.get("policy_version"), c.get("policy_base"), c.get("policy_precision"),
                 c.get("checkpoint_id")) for c in calls}) != 1:
            raise ValueError(f"Policy changed within one rollout in {run_dir}")
        requests = [json.loads(line) for line in (run_dir / "context_requests.jsonl").read_text().splitlines()
                    if line.strip()]
        request_map = request_compaction_map(requests)
        segments = []
        for call in calls:
            if call.get("request_kind") != "agent" or not call.get("training_eligible"):
                raise ValueError(f"Ineligible model call in {run_dir}")
            sampling = call.get("sampling") or {}
            if sampling.get("temperature") != 1.0 or sampling.get("top_p") != 1.0:
                raise ValueError(f"GRPO collection requires explicit temperature=1 and top_p=1 in {run_dir}")
            key = (call["rollout_id"], call["segment_index"])
            matched = request_map.pop(key, None)
            if matched is None:
                raise ValueError(f"No matching context request for {key}")
            request, compaction_index = matched
            for field in ("policy_version", "policy_base", "policy_precision", "checkpoint_id"):
                if call.get(field) != request.get(field):
                    raise ValueError(f"Mismatched {field} in {run_dir}")
            if call["policy_version"] != args.policy_version or call["policy_base"] != result["model"]:
                raise ValueError(f"Policy provenance differs from run result in {run_dir}")
            response = call["response"]
            if response.get("model") != call.get("served_model"):
                raise ValueError(f"Serving model differs from captured provenance in {run_dir}")
            choice = response["choices"][0]
            prompt = call["prompt_token_ids"]
            completion = call["completion_token_ids"]
            token_logs = (choice.get("logprobs") or {}).get("content")
            selected = call["selected_logprobs"]
            if prompt != request["input_token_ids"]:
                raise ValueError(f"Prompt token IDs differ from actual request in {run_dir}")
            if (prompt != response.get("prompt_token_ids") or not completion or token_logs is None
                    or len(completion) != len(token_logs) or len(selected) != len(completion)):
                raise ValueError(f"Missing exact completion IDs/logprobs in {run_dir}")
            for token_id, token_log, logprob in zip(completion, token_logs, selected):
                if token_log.get("token") != f"token_id:{token_id}" or logprob != token_log["logprob"]:
                    raise ValueError(f"Completion logprob token ID mismatch in {run_dir}")
            segments.append({
                "input_ids": prompt + completion,
                "action_mask": [False] * len(prompt) + [True] * len(completion),
                "old_logprobs": [None] * len(prompt) + selected,
                "resum_segment_index": compaction_index,
            })
        if request_map:
            raise ValueError(f"Missing captured model calls for {len(request_map)} requests in {run_dir}")
        precision = "bf16" if result["model"] == "gemma-4-31b-it" else "quantized"
        records.append({
            "task_id": result["instance_id"], "rollout_id": result["rollout_id"],
            "policy_version": args.policy_version,
            "policy_base": result["model"], "policy_precision": precision,
            "policy_checkpoint": calls[0]["checkpoint_id"],
            "base_checkpoint_sha256": args.base_checkpoint_sha256,
            "reward": float(result["verification"]["resolved"]),
            "reward_source": "grader:" + result["grader_version"],
            "segments": segments,
        })
    output = Path(args.output)
    output.write_text(json.dumps(records))
    summary = load_rollouts(output, expected_policy_version=args.policy_version)
    print(json.dumps({"output": str(output), "rollouts": len(summary),
                      "task_groups": len({r.task_id for r in summary})}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("inspect", help="validate exact-token rollout collection")
    check.add_argument("rollouts")
    check.add_argument("--group-size", type=int, default=4)
    check.add_argument("--policy-version")
    check.set_defaults(func=inspect_input)
    prepare = sub.add_parser("prepare", help="join captured calls and held-out rewards")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--policy-version", required=True)
    prepare.add_argument("--base-checkpoint-sha256", required=True)
    prepare.add_argument("run_dirs", type=Path, nargs="+")
    prepare.set_defaults(func=prepare_rollouts)
    parity = sub.add_parser("attention-parity", help="one-GPU BF16 real-weight Flex/SDPA gate")
    parity.add_argument("--base", type=Path, default=BASE)
    parity.set_defaults(func=gpu_parity_only)
    frozen = sub.add_parser("parity-only-three-5090",
                            help="three-rank frozen vLLM/HF raw-logprob audit; no optimizer or adapter")
    frozen.add_argument("--base", type=Path, default=BASE)
    frozen.add_argument("--rollouts", required=True)
    frozen.add_argument("--policy-version", required=True)
    frozen.add_argument("--attention-backend", choices=("sdpa", "flex_attention"),
                        required=True)
    frozen.add_argument("--rank", type=int, default=32)
    frozen.add_argument("--alpha", type=int, default=64)
    frozen.add_argument("--chunk-size", type=int, default=128)
    frozen.add_argument("--parity-mean-tolerance", type=float, default=0.1)
    frozen.add_argument("--parity-max-tolerance", type=float, default=0.5)
    frozen.set_defaults(func=parity_only_three_5090, fsdp_cpu_offload_first_layers=60,
                        chunked_lora_delta=False, learning_rate=1e-5)
    for name, handler in (("probe", gpu_probe), ("train-step", train_step)):
        command = sub.add_parser(name)
        command.add_argument("--base", type=Path, default=BASE)
        command.add_argument("--output", type=Path)
        command.add_argument("--rank", type=int, default=32)
        command.add_argument("--alpha", type=int, default=64)
        command.add_argument("--learning-rate", type=float, default=1e-5)
        command.add_argument("--chunk-size", type=int, default=128)
        command.add_argument("--attention-backend", choices=("sdpa", "flex_attention"),
                             default="sdpa")
        command.set_defaults(func=handler)
        if name == "probe":
            command.add_argument("--group-checkpoint-four", action="store_true",
                                 help="Opt-in four-layer outer checkpoints on all 60 text layers")
            command.add_argument("--chunked-lora-delta", action="store_true",
                                 help="Opt-in bounded-memory FP32 LoRA delta")
            command.add_argument("--lora-delta-chunk-size", type=int, default=1024)
            command.add_argument("--selected-tokens", type=int, default=256)
            command.add_argument("--probe-lengths", default="8192,32768",
                                 help="Explicit sequence gates: 8192 or 8192,32768; "
                                      "isolated 32768 requires --memory-diagnostic")
            command.add_argument("--memory-diagnostic", action="store_true",
                                 help="Count offloaded tensors in an isolated 8k or 32k probe")
            command.add_argument("--three-5090-rank-diagnostic", action="store_true",
                                 help="Diagnostic only: three FSDP ranks on CUDA_VISIBLE_DEVICES=0,1,5")
            command.add_argument("--unpinned-cpu-offload", action="store_true",
                                 help="Diagnostic only: use pageable saved-tensor CPU copies")
            command.add_argument("--fsdp-cpu-offload-first-layers", type=int,
                                 choices=(0, 24, 48, 60), default=0,
                                 help="Diagnostic only: pageable FSDP2 CPU shards for first 24, 48, or 60 text layers")
            command.add_argument("--reclaim-file-cache-gib", type=float, default=0.0,
                                 help="First60 32k diagnostic only: one cgroup-v2 file-cache reclaim (max 56 GiB)")
            command.add_argument("--trim-cache-before-backward", action="store_true",
                                 help="32k diagnostic only: release unused CUDA cache before backward")
            command.add_argument("--min-host-available-gib", type=float, default=32)
        else:
            command.add_argument("--rollouts", required=True)
            command.add_argument("--policy-version", required=True)
            command.add_argument("--next-policy-version", required=True)
            command.add_argument("--clip-epsilon", type=float, default=0.2)
            command.add_argument("--max-grad-norm", type=float, default=1.0)
            command.add_argument("--parity-mean-tolerance", type=float, default=0.1)
            command.add_argument("--parity-max-tolerance", type=float, default=0.5)
            command.add_argument("--resume", type=Path)
            command.add_argument("--diagnostic-one-task-group", action="store_true",
                                 help="One complete four-rollout task group; discard adapter and restart full update from base")
            command.add_argument("--skip-zero-advantage-segments", action="store_true",
                                 help="Skip zero-advantage calls after preserving full-batch GRPO denominators")
            command.add_argument("--capture-post-update-hf", action="store_true",
                                 help="Capture bounded trained HF logprobs on all ranks after adapter reload; rank 0 writes the artifact")
            command.add_argument("--three-5090-rank-train-step", action="store_true",
                                 help="Opt in to guarded three-rank training on physical GPUs 0,1,5")
            command.add_argument("--fsdp-cpu-offload-first-layers", type=int,
                                 choices=(0, 60), default=0)
            command.add_argument("--chunked-lora-delta", action="store_true")
            command.add_argument("--lora-delta-chunk-size", type=int, default=1024)
            command.add_argument("--unpinned-cpu-offload", action="store_true")
            command.add_argument("--trim-cache-before-backward", action="store_true")
            command.add_argument("--min-host-available-gib", type=float, default=32)
            command.add_argument("--min-gpu-headroom-gib", type=float, default=1)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
