"""One-4090 real-checkpoint LoRA parity and peak gate; no trainer mutation."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import MethodType

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from resum_saved_tensor_8k import (BASE, FLEX_KERNEL_OPTIONS, GIB,
                                   host_available_gib, load_two_real_layers,
                                   measured_save_on_cpu)
from resum_lora_chunk_candidate import install_chunked_lora


def compare(actual, reference):
    difference = (actual.float() - reference.float()).double()
    norm = reference.double().norm().clamp_min(1e-12)
    return dict(max_abs=difference.abs().max().item(), relative_l2=(difference.norm()/norm).item())


def run(model, ids, label, min_host_gib):
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stats = {}
    projections = {}
    input_gradients = {}
    handles = []
    for index, layer in enumerate(model.layers):
        for name in ("q_proj", "v_proj"):
            module = getattr(layer.self_attn, name)
            if not hasattr(module, "lora_A"):
                continue
            key = f"layers.{index}.{name}"
            def capture(_, inputs, output, key=key):
                projections[key] = output.detach().cpu().clone()
                if inputs[0].requires_grad:
                    inputs[0].register_hook(
                        lambda grad, key=key: input_gradients.__setitem__(
                            key, grad.detach().cpu().clone()))
            handles.append(module.register_forward_hook(capture))
    start = time.monotonic()
    with measured_save_on_cpu(stats, min_host_available_gib=min_host_gib):
        output = model(input_ids=ids, use_cache=False,
                       kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state
    torch.cuda.synchronize()
    forward_peak = torch.cuda.max_memory_allocated()/GIB
    (output.float().square().mean()).backward()
    torch.cuda.synchronize()
    gradients = {name: p.grad.detach().cpu().clone() for name,p in model.named_parameters()
                 if p.requires_grad and p.grad is not None}
    expected = {name for name,p in model.named_parameters() if p.requires_grad}
    if set(gradients) != expected:
        raise RuntimeError(f"Missing gradients: {sorted(expected-set(gradients))}")
    result = dict(label=label, output=output.detach().cpu().clone(), gradients=gradients,
                  projections=projections, input_gradients=input_gradients,
                  forward_peak_allocated_gib=forward_peak,
                  total_peak_allocated_gib=torch.cuda.max_memory_allocated()/GIB,
                  total_peak_reserved_gib=torch.cuda.max_memory_reserved()/GIB,
                  saved_cuda_gib=stats["cuda_bytes"]/GIB,
                  host_available_gib=host_available_gib(), seconds=time.monotonic()-start)
    del output
    for handle in handles:
        handle.remove()
    return result


def bf16_forward(self, x):
    # Cast B for the second matmul while retaining FP32 parameter gradients.
    delta = torch.nn.functional.linear(
        torch.nn.functional.linear(x, self.lora_A.weight.to(x.dtype)),
        self.lora_B.weight.to(x.dtype)) * self.scaling
    return self.base_layer(x) + delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-tokens", type=int, choices=(1056,8192), required=True)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--min-host-available-gib", type=float, default=32)
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("Explicit enable and physical GPU 3 mask required")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Exactly one BF16 CUDA GPU required")
    if host_available_gib() < args.min_host_available_gib + 16:
        raise RuntimeError("Insufficient initial host headroom")
    torch.cuda.set_per_process_memory_fraction(0.75, 0)
    torch.manual_seed(991)
    model, head = load_two_real_layers(BASE, torch.device("cuda",0))
    del head
    # A nonzero B exercises gradients through both LoRA matrices and the input.
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name.endswith("lora_B.weight"):
                p.normal_(std=0.001)
    torch.manual_seed(992)
    ids = torch.randint(10,model.config.vocab_size-10,(1,args.sequence_tokens),device="cuda")
    ids[0,0] = 2
    manifest = dict(event="lora_chunk_manifest", gpu="3", tokens=args.sequence_tokens,
                    rank=32, alpha=64, chunk_size=args.chunk_size, memory_fraction=0.75,
                    checkpoint_index_sha256=hashlib.sha256(
                        (BASE/"model.safetensors.index.json").read_bytes()).hexdigest(),
                    candidate_sha256=hashlib.sha256((HERE/"resum_lora_chunk_candidate.py").read_bytes()).hexdigest())
    print(json.dumps(manifest),flush=True)
    baseline = run(model,ids,"fp32_reference",args.min_host_available_gib)
    install_chunked_lora(model,chunk_size=args.chunk_size)
    candidate = run(model,ids,"fp32_chunked",args.min_host_available_gib)
    parity = dict(output=compare(candidate["output"],baseline["output"]),
                  projections={name:compare(candidate["projections"][name],value)
                               for name,value in baseline["projections"].items()},
                  input_gradients={name:compare(candidate["input_gradients"][name],value)
                                   for name,value in baseline["input_gradients"].items()},
                  gradients={name:compare(candidate["gradients"][name],value)
                             for name,value in baseline["gradients"].items()})
    for result in (baseline,candidate):
        print(json.dumps({"event":"lora_chunk_measurement",**{
            key:value for key,value in result.items() if key not in ("output","gradients","projections","input_gradients")}}),flush=True)
    print(json.dumps(dict(event="lora_chunk_parity",tokens=args.sequence_tokens,**parity)),flush=True)
    if parity["output"]["relative_l2"] > 0.005 or any(
            metric["relative_l2"] > 0.005 for group in (parity["projections"],
            parity["input_gradients"],parity["gradients"]) for metric in group.values()):
        raise RuntimeError("Chunked FP32 LoRA parity failed")
    if args.sequence_tokens == 1056:
        # Small arithmetic alternative, measured against the same real weights.
        for layer in model.layers:
            for name in ("q_proj","v_proj"):
                module = getattr(layer.self_attn,name)
                if hasattr(module,"lora_A"):
                    module.forward=MethodType(bf16_forward,module)
        bf16 = run(model,ids,"bf16_matmul",args.min_host_available_gib)
        print(json.dumps(dict(event="lora_bf16_parity",tokens=args.sequence_tokens,
                              output=compare(bf16["output"],baseline["output"]),
                              gradients={name:compare(bf16["gradients"][name],value)
                                         for name,value in baseline["gradients"].items()},
                              peak_allocated_gib=bf16["total_peak_allocated_gib"])),flush=True)


if __name__ == "__main__":
    main()
