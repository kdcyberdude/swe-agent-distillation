import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Replicate, Shard
from safetensors.torch import load_file

from training_state import export_training_state


def distributed_export(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + str(Path(directory) / "rendezvous"),
                            rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        values = [torch.arange(15, dtype=torch.float32).reshape(5, 3), torch.arange(6.).reshape(2, 3)]
        parameters = [torch.nn.Parameter(distribute_tensor(v, mesh, [placement]))
                      for v, placement in zip(values, [Shard(0), Replicate()])]
        optimizer = torch.optim.AdamW(parameters)
        for p in parameters:
            optimizer.state[p] = {"step": torch.tensor(2.), "exp_avg": p.detach() * .1,
                                  "exp_avg_sq": p.detach().square() * .01}
        export_training_state(parameters, ["lora_A.weight", "lora_B.weight"], optimizer,
                              directory, rank, gather_adapters=True)
        saved = load_file(str(Path(directory) / f"rank{rank}.training-state.safetensors"))
        assert torch.equal(saved["parameter_0"], parameters[0].to_local())
        assert torch.equal(saved["optimizer_0_exp_avg"], optimizer.state[parameters[0]]["exp_avg"].to_local())
        metadata = json.loads((Path(directory) / f"rank{rank}.training-state.json").read_text())
        assert metadata["tensors"]["parameter_0"]["global_shape"] == [5, 3]
        assert metadata["tensors"]["parameter_0"]["local_shape"] == ([3, 3] if rank == 0 else [2, 3])
        assert metadata["tensors"]["parameter_0"]["placements"] == ["S(0)"]
        assert metadata["tensors"]["parameter_0"]["mesh_coordinate"] == [rank]
        assert metadata["tensors"]["parameter_1"]["placements"] == ["R"]
        assert metadata["tensors"]["optimizer_0_step"]["distributed"] is False
    finally:
        dist.destroy_process_group()


def test_true_distributed_shard_and_replicate_export(tmp_path):
    mp.spawn(distributed_export, args=(str(tmp_path),), nprocs=2, join=True)
    full = load_file(str(tmp_path / "adapters.full.safetensors"))
    assert torch.equal(full["lora_A.weight"], torch.arange(15.).reshape(5, 3))
    assert torch.equal(full["lora_B.weight"], torch.arange(6.).reshape(2, 3))
    assert not torch.cuda.is_initialized()


def test_local_bf16_adam_and_finite_gate(tmp_path):
    p = torch.nn.Parameter(torch.arange(4, dtype=torch.bfloat16).reshape(2, 2))
    optimizer = torch.optim.AdamW([p])
    p.grad = torch.ones_like(p)
    optimizer.step()
    original = p.clone()
    export_training_state([p], ["lora_A.weight"], optimizer, tmp_path, 0)
    saved = load_file(str(tmp_path / "rank0.training-state.safetensors"))
    assert torch.equal(saved["parameter_0"], original)
    assert saved["optimizer_0_step"] == 1
    assert not (tmp_path / "adapters.full.safetensors").exists()
    with torch.no_grad():
        p[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Nonfinite"):
        export_training_state([p], ["lora_A.weight"], optimizer, tmp_path, 0)


def test_frozen_base_not_exportable(tmp_path):
    p = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    with pytest.raises(ValueError, match="Only trainable LoRA"):
        export_training_state([p], ["base.weight"], torch.optim.AdamW([p]), tmp_path, 0)
