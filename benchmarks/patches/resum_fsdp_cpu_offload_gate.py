"""Isolated one-GPU real-checkpoint FSDP2 CPU-offload parity and memory gate."""

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy, fully_shard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from resum_saved_tensor_8k import (BASE, FLEX_KERNEL_OPTIONS, GIB,
                                   host_available_gib, load_two_real_layers,
                                   measured_save_on_cpu)
from resum_training import save_adapter, verify_adapter_reload


def run(mode, ids):
    torch.manual_seed(991)
    model, head = load_two_real_layers(BASE, torch.device("cuda:0"))
    del head
    for index, layer in enumerate(model.layers):
        offload = mode == "offload" or (mode == "mixed" and index == 0)
        fully_shard(layer, offload_policy=CPUOffloadPolicy(pin_memory=False)
                    if offload else OffloadPolicy())
    fully_shard(model)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    placement = {}
    for name, parameter in model.named_parameters():
        if name.endswith("lora_A.weight"):
            local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
            placement[name] = str(local.device)
    state_keys = sorted(model.state_dict())
    loaded = torch.cuda.memory_allocated() / GIB
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with measured_save_on_cpu({}, min_host_available_gib=32):
        output = model(input_ids=ids, use_cache=False,
                       kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state
    torch.cuda.synchronize()
    after_forward = torch.cuda.memory_allocated() / GIB
    forward_peak = torch.cuda.max_memory_allocated() / GIB
    value = output.float().square().mean()
    value.backward()
    torch.cuda.synchronize()
    grads = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                raise RuntimeError(f"Missing LoRA gradient: {name}")
            grad = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            grads[name] = grad.detach().cpu().clone()
    local_square = torch.zeros((), dtype=torch.float32, device="cuda")
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            grad = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            local_square += grad.float().square().sum().to("cuda")
    dist.all_reduce(local_square, op=dist.ReduceOp.SUM)
    grad_norm = local_square.sqrt().item()
    if not 0 < grad_norm < float("inf"):
        raise RuntimeError("Invalid mixed-device LoRA gradient norm")
    after_backward = torch.cuda.memory_allocated() / GIB
    peak = torch.cuda.max_memory_allocated() / GIB
    peak_reserved = torch.cuda.max_memory_reserved() / GIB
    optimizer.step()
    optimizer_state_devices = sorted({str(t.device) for state in optimizer.state.values()
                                      for t in state.values() if isinstance(t, torch.Tensor)})
    class Policy(torch.nn.Module):
        def __init__(self, text_model):
            super().__init__()
            self.text_model = text_model

        def forward(self, input_ids):
            return self.text_model(input_ids=input_ids, use_cache=False,
                                   kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state

    with tempfile.TemporaryDirectory(prefix="resum-fsdp-offload-") as directory:
        policy = Policy(model)
        adapter_digest = save_adapter(policy, Path(directory), rank=32, alpha=64, base=BASE)
        adapter_reload_equal = verify_adapter_reload(policy, Path(directory), rank=0)
    if not adapter_reload_equal:
        raise RuntimeError("Adapter export/reload changed model output")
    result = dict(output=output.detach().cpu().clone(), grads=grads,
                  placement=placement, state_keys=state_keys,
                  optimizer_state_devices=optimizer_state_devices,
                  grad_norm=grad_norm,
                  adapter_digest=adapter_digest,
                  adapter_reload_equal=adapter_reload_equal,
                  loaded_gib=loaded,
                  after_forward_gib=after_forward, forward_peak_gib=forward_peak,
                  after_backward_gib=after_backward, peak_allocated_gib=peak,
                  peak_reserved_gib=peak_reserved, seconds=time.monotonic()-start,
                  host_available_gib=host_available_gib())
    del optimizer, model, output, value
    gc.collect()
    torch.cuda.empty_cache()
    return result


def compare(a, b):
    a, b = a.float(), b.float()
    return dict(exact=torch.equal(a, b),
                max_abs=(a-b).abs().max().item(),
                relative_l2=((a-b).norm()/b.norm().clamp_min(1e-12)).item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "offload", "mixed"), required=True)
    parser.add_argument("--reference", type=Path, default=Path("/tmp/resum_fsdp_cpu_offload_reference.pt"))
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("Requires explicit enable and physical GPU 4 only")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires exactly one BF16 GPU")
    if host_available_gib() < 48:
        raise RuntimeError("Requires 48 GiB initial host reserve")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.75, 0)
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29644", rank=0, world_size=1)
    try:
        torch.manual_seed(992)
        ids = torch.randint(10, 10000, (1, 1056), device="cuda")
        ids[0, 0] = 2
        print(json.dumps(dict(event="fsdp_cpu_offload_manifest", gpu=4,
                              torch=torch.__version__, tokens=1056,
                              checkpoint_index_sha256=hashlib.sha256(
                                  (BASE/"model.safetensors.index.json").read_bytes()).hexdigest(),
                              gate_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),
              flush=True)
        result = run(args.mode, ids)
        print(json.dumps(dict(event="fsdp_cpu_offload_memory", label=args.mode,
                              **{k:v for k,v in result.items() if k not in ("output", "grads", "state_keys")})),
              flush=True)
        if args.mode == "baseline":
            torch.save(result, args.reference)
            return
        baseline = torch.load(args.reference, map_location="cpu", weights_only=True)
        parity = dict(output=compare(result["output"], baseline["output"]),
                      gradients={name:compare(result["grads"][name], value)
                                 for name,value in baseline["grads"].items()})
        print(json.dumps(dict(event="fsdp_cpu_offload_parity", **parity)), flush=True)
        if set(result["grads"]) != set(baseline["grads"]):
            raise RuntimeError("LoRA gradient keys differ")
        if result["state_keys"] != baseline["state_keys"]:
            raise RuntimeError("State dict keys differ")
        if not parity["output"]["exact"] or not all(
                item["exact"] for item in parity["gradients"].values()):
            raise RuntimeError("Exact output or LoRA gradient parity failed")
        expected_devices = ["cpu"] if args.mode == "offload" else ["cpu", "cuda:0"]
        if result["optimizer_state_devices"] != expected_devices:
            raise RuntimeError("Optimizer state placement differs from policy")
        if args.mode == "offload" and set(result["placement"].values()) != {"cpu"}:
            raise RuntimeError("Sharded LoRA parameter did not move to CPU")
        if args.mode == "mixed" and set(result["placement"].values()) != {"cpu", "cuda:0"}:
            raise RuntimeError("Mixed shard placement differs from policy")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
