"""Check trainer-style local safetensors assignment into a real offloaded Gemma layer."""

import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from resum_saved_tensor_8k import BASE, host_available_gib
from resum_training import real_parity_config


def main():
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("Requires explicit enable and physical GPU 4 only")
    if host_available_gib() < 48:
        raise RuntimeError("Requires 48 GiB initial host reserve")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.75, 0)
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29647", rank=0, world_size=1)
    try:
        with torch.device("meta"):
            layer = Gemma4TextDecoderLayer(real_parity_config(BASE), layer_idx=0)
        mesh = init_device_mesh("cuda", (1,))
        fully_shard(layer, mesh=mesh, offload_policy=CPUOffloadPolicy(pin_memory=False))
        index = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
        state = layer.state_dict()
        loaded = {}
        files = {}
        for name, target in state.items():
            source = "model.language_model.layers.0." + name
            if name.endswith("layer_scalar"):
                value = torch.ones(target.shape, dtype=torch.bfloat16)
            else:
                filename = index[source]
                if filename not in files:
                    files[filename] = safe_open(BASE / filename, framework="pt", device="cpu")
                value = files[filename].get_tensor(source)
            loaded[name] = (distribute_tensor(value, mesh, target.placements).cpu()
                            if isinstance(target, DTensor) else value.to("cuda"))
        layer.load_state_dict(loaded, strict=True, assign=True)
        files.clear()
        loaded.clear()
        devices = {str(p.to_local().device) for p in layer.parameters() if isinstance(p, DTensor)}
        meta = [name for name, value in layer.state_dict().items() if value.is_meta]
        if devices != {"cpu"} or meta:
            raise RuntimeError(f"Offloaded layer placement invalid: {devices=}, {meta=}")
        layer.unshard()
        torch.cuda.synchronize()
        unsharded_devices = {str(p.device) for p in layer.parameters()}
        layer.reshard()
        sharded_devices = {str(p.to_local().device) for p in layer.parameters()}
        if unsharded_devices != {"cuda:0"} or sharded_devices != {"cpu"}:
            raise RuntimeError("Unshard/reshard did not round-trip CPU and CUDA")
        print(json.dumps(dict(event="real_layer_local_shard_load", gpu=4,
                              parameter_count=len(state), state_keys_preserved=set(state)==set(layer.state_dict()),
                              post_load_devices=sorted(devices), unsharded_devices=sorted(unsharded_devices),
                              resharded_devices=sorted(sharded_devices),
                              host_available_gib=host_available_gib())), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
