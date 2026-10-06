"""Two-rank NCCL gate for adapter export and reload with CPU DTensor shards."""

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from torch.distributed import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
        raise RuntimeError("Requires explicit enable and physical GPUs 0,1 only")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("Requires exactly two ranks and two visible GPUs")
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(0.15, rank)
    dist.init_process_group("nccl")
    try:
        spec = importlib.util.spec_from_file_location("resum_adapter_candidate", args.trainer)
        trainer = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = trainer
        spec.loader.exec_module(trainer)
        mesh = init_device_mesh("cuda", (2,))

        class Adapter(nn.Module):
            def __init__(self):
                super().__init__()
                for name, shape in (("lora_A", (6, 4)), ("lora_B", (4, 6))):
                    module = nn.Module()
                    values = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
                    values = values / 16 + (1 if name == "lora_B" else 0)
                    module.weight = nn.Parameter(distribute_tensor(values, mesh, [Shard(0)]).cpu())
                    setattr(self, name, module)

        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.text_model = nn.Module()
                self.text_model.layer = Adapter()

            def forward(self, ids):
                state = trainer.adapter_state(self)
                return sum(value.sum() for value in state.values()).to(ids.device).expand(1, 1)

        policy = Policy()
        expected = trainer.adapter_state(policy)
        if not all(value.device.type == "cpu" for value in policy.state_dict().values()):
            raise RuntimeError("Expected CPU DTensor shards")
        directories = [tempfile.mkdtemp(prefix="resum-cpu-adapter-") if rank == 0 else None]
        dist.broadcast_object_list(directories, src=0)
        output = Path(directories[0])
        digest = trainer.save_adapter(policy, output, rank=6, alpha=12, base=output)
        with safe_open(output / "adapter_model.safetensors", framework="pt", device="cpu") as reader:
            for name, value in expected.items():
                if not torch.equal(reader.get_tensor(name), value):
                    raise RuntimeError(f"Export differs: {name}")
        for value in policy.state_dict().values():
            value.add_(1)
        trainer.load_adapter(policy, output)
        if any(not torch.equal(value, expected[name])
               for name, value in trainer.adapter_state(policy).items()):
            raise RuntimeError("Reload differs from export")
        if not trainer.verify_adapter_reload(policy, output, rank=rank):
            raise RuntimeError("Verify reload failed")
        dist.barrier()
        if rank == 0:
            shutil.rmtree(directories[0])
        print(json.dumps({"rank": rank, "digest": digest, "exact": True,
                          "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)}), flush=True)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    else:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
