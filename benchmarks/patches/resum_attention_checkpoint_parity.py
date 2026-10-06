"""One-GPU BF16 attention parity using actual Gemma 4 text checkpoint tensors."""

import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, Gemma4TextRotaryEmbedding


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "models/gemma-4-31b-it"
TILES = {"num_stages": 1, "BLOCK_M": 32, "BLOCK_N": 32,
         "bwd_BLOCK_M1": 16, "bwd_BLOCK_N1": 16,
         "bwd_BLOCK_M2": 16, "bwd_BLOCK_N2": 16}


def config_for_layers():
    source = AutoConfig.from_pretrained(BASE).text_config.to_dict()
    source["num_hidden_layers"] = 2
    source["layer_types"] = ["sliding_attention", "full_attention"]
    source["per_layer_config"] = {"1": {"head_dim": 512, "num_key_value_heads": 4}}
    source["use_cache"] = False
    return Gemma4TextConfig.from_dict(source)


def load_model(config, backend, weight_map):
    config._attn_implementation = backend
    with torch.device("meta"):
        model = Gemma4TextModel(config)
    loaded = {}
    for name, target in model.state_dict().items():
        source = "model.language_model." + name.replace("layers.1.", "layers.5.")
        if source not in weight_map:
            raise KeyError(source)
        with safe_open(BASE / weight_map[source], framework="pt", device="cpu") as reader:
            tensor = reader.get_tensor(source)
        if tuple(tensor.shape) != tuple(target.shape):
            raise ValueError(f"{name}: {tuple(tensor.shape)} != {tuple(target.shape)}")
        loaded[name] = tensor.to(device="cuda", dtype=torch.bfloat16)
        del tensor
    model.load_state_dict(loaded, strict=True, assign=True)
    del loaded
    model.embed_tokens.embed_scale = nn.Buffer(
        torch.tensor(math.sqrt(config.hidden_size), device="cuda"), persistent=False)
    fresh_rotary = Gemma4TextRotaryEmbedding(config)
    for name, value in fresh_rotary.named_buffers():
        setattr(model.rotary_emb, name, nn.Buffer(value.to("cuda"), persistent=False))
    for name, value in list(model.named_parameters()) + list(model.named_buffers()):
        if value.is_meta:
            raise RuntimeError(f"Unloaded meta tensor: {name}")
    for param in model.parameters():
        param.requires_grad_(False)
    for layer in model.layers:
        layer.self_attn.q_proj.weight.requires_grad_(True)
    return model


def run(backend, config, weight_map, ids, cotangent):
    model = load_model(config, backend, weight_map)
    layers = {}
    handles = [layer.register_forward_hook(
        lambda module, inputs, output, index=index: layers.__setitem__(
            index, output.detach().float().cpu()))
        for index, layer in enumerate(model.layers)]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    kwargs = {"kernel_options": TILES} if backend == "flex_attention" else {}
    output = model(input_ids=ids, use_cache=False, **kwargs).last_hidden_state
    (output.float() * cotangent).sum().backward()
    torch.cuda.synchronize()
    result = {"backend": backend, "seconds": time.monotonic() - started,
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
              "output": output.detach().float().cpu(), "layers": layers,
              "q_gradients": {index: layer.self_attn.q_proj.weight.grad.detach().float().cpu()
                              for index, layer in enumerate(model.layers)}}
    for handle in handles:
        handle.remove()
    del model, output
    torch.cuda.empty_cache()
    return result


def delta(candidate, reference):
    reference_norm = reference.double().norm().item()
    candidate_norm = candidate.double().norm().item()
    diff = candidate.double() - reference.double()
    diff_norm = diff.norm().item()
    cosine = ((candidate_norm**2 + reference_norm**2 - diff_norm**2)
              / (2 * candidate_norm * reference_norm))
    return {"relative_l2": diff_norm / max(reference_norm, 1e-30),
            "max_abs": diff.abs().max().item(), "cosine": cosine,
            "reference_norm": reference_norm, "candidate_norm": candidate_norm}


def main():
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or not torch.cuda.is_available():
        raise RuntimeError("Explicit RESUM_ENABLE_GPU=1 and CUDA are required")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16 GPU")
    torch.cuda.set_device(0)
    config = config_for_layers()
    weight_map = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(314)
    ids = torch.randint(10, config.vocab_size - 10, (1, 1056), device="cuda")
    cotangent = torch.randn((1, 1056, config.hidden_size), device="cuda", dtype=torch.float32)
    reference = run("sdpa", config, weight_map, ids, cotangent)
    print(json.dumps({"event": "case_finished", "backend": "sdpa",
                      "seconds": reference["seconds"],
                      "peak_allocated_gib": reference["peak_allocated_gib"]}), flush=True)
    candidate = run("flex_attention", config, weight_map, ids, cotangent)
    print(json.dumps({"event": "checkpoint_attention_parity",
                      "gpu": torch.cuda.get_device_name(),
                      "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "sequence_tokens": ids.shape[1], "sliding_window": config.sliding_window,
                      "layers": {"0": "checkpoint layer 0 (sliding)",
                                 "1": "checkpoint layer 5 (full)"},
                      "weights": "actual BF16 embed, layer 0, layer 5, and final norm",
                      "flex_kernel_options": TILES,
                      "sdpa_seconds": reference["seconds"],
                      "flex_seconds": candidate["seconds"],
                      "sdpa_peak_allocated_gib": reference["peak_allocated_gib"],
                      "flex_peak_allocated_gib": candidate["peak_allocated_gib"],
                      "final": delta(candidate["output"], reference["output"]),
                      "layer_outputs": {str(i): delta(candidate["layers"][i],
                                                       reference["layers"][i]) for i in (0, 1)},
                      "q_gradients": {str(i): delta(candidate["q_gradients"][i],
                                                     reference["q_gradients"][i]) for i in (0, 1)}}),
          flush=True)


if __name__ == "__main__":
    main()
