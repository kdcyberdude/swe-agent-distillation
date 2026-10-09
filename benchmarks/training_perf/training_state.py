"""Export adapter/Adam state without serializing DTensor as a plain tensor."""
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from safetensors.torch import save_file


def tensor_record(value):
    local = value.to_local() if isinstance(value, DTensor) else value
    local = local.detach().cpu().contiguous().clone()
    if not torch.isfinite(local).all():
        raise RuntimeError("Nonfinite adapter or optimizer state")
    metadata = {"global_shape": list(value.shape), "local_shape": list(local.shape),
                "dtype": str(local.dtype), "distributed": isinstance(value, DTensor)}
    if isinstance(value, DTensor):
        metadata.update(placements=[str(p) for p in value.placements],
                        mesh_ranks=value.device_mesh.mesh.tolist(),
                        mesh_coordinate=value.device_mesh.get_coordinate())
    return local, metadata


def export_training_state(parameters, names, optimizer, output, rank, *, gather_adapters=False):
    """All ranks call in matching order; full gather includes only trainable adapters.

    Local files retain shard geometry and Adam state. The optional rank0 full
    adapter file can be loaded into a common native scorer; it is not an Adam
    checkpoint and never gathers frozen base weights.
    """
    if len(parameters) != len(names) or len(set(names)) != len(names):
        raise ValueError("Adapter names must uniquely match parameters")
    if any(not p.requires_grad or "lora_" not in name for name, p in zip(names, parameters)):
        raise ValueError("Only trainable LoRA parameters may be exported")
    if any(isinstance(p, DTensor) for p in parameters) and not dist.is_initialized():
        raise RuntimeError("Distributed state export requires its live process group")
    state, records, full = {}, {}, {}
    for index, (name, parameter) in enumerate(zip(names, parameters)):
        key = f"parameter_{index}"
        state[key], records[key] = tensor_record(parameter)
        records[key]["parameter_name"] = name
        for label, value in optimizer.state[parameter].items():
            if isinstance(value, torch.Tensor):
                state_key = f"optimizer_{index}_{label}"
                state[state_key], records[state_key] = tensor_record(value)
                records[state_key].update(parameter_name=name, optimizer_key=label)
        if gather_adapters:
            value = parameter.detach().full_tensor() if isinstance(parameter, DTensor) else parameter.detach()
            if rank == 0:
                full[name], _ = tensor_record(value)
            del value
    output = Path(output)
    save_file(state, str(output / f"rank{rank}.training-state.safetensors"))
    metadata = {"format": "sft_local_adapter_adam_state_v1", "rank": rank,
                "world_size": dist.get_world_size() if dist.is_initialized() else 1,
                "scope": "rank-local adapters and tensor Adam state; mesh metadata required for shard restore",
                "parameter_names": names, "tensors": records,
                "full_adapter_file": "adapters.full.safetensors" if gather_adapters else None}
    (output / f"rank{rank}.training-state.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if gather_adapters and rank == 0:
        save_file(full, str(output / "adapters.full.safetensors"))
    return metadata
