"""One-GPU Gemma 4 attention numerical diagnostic; no 31B checkpoint is loaded."""

import json
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel


TILES = {"num_stages": 1, "BLOCK_M": 32, "BLOCK_N": 32,
         "bwd_BLOCK_M1": 16, "bwd_BLOCK_N1": 16,
         "bwd_BLOCK_M2": 16, "bwd_BLOCK_N2": 16}
COMMON = dict(vocab_size=128, hidden_size=512, intermediate_size=1024,
              num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, num_global_key_value_heads=2,
              head_dim=256, global_head_dim=512,
              layer_types=["sliding_attention", "full_attention"],
              sliding_window=1024, hidden_size_per_layer_input=0,
              attention_k_eq_v=True, attention_dropout=0.0)


def run(backend, dtype, state, ids, cotangent):
    config = Gemma4TextConfig(**COMMON)
    config._attn_implementation = backend
    model = Gemma4TextModel(config).to(device="cuda", dtype=dtype)
    model.load_state_dict(state)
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
    result = {
        "backend": backend, "dtype": str(dtype), "seconds": time.monotonic() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "output": output.detach().float().cpu(),
        "layers": layers,
        "q_gradients": {index: layer.self_attn.q_proj.weight.grad.detach().float().cpu()
                        for index, layer in enumerate(model.layers)},
    }
    for handle in handles:
        handle.remove()
    del output, model
    torch.cuda.empty_cache()
    return result


def difference(a, b):
    delta = (a - b).float()
    return {"relative_l2": delta.norm().item() / max(b.float().norm().item(), 1e-30),
            "max_abs": delta.abs().max().item(),
            "cosine": torch.nn.functional.cosine_similarity(
                a.flatten().float(), b.flatten().float(), dim=0).item()}


def main():
    if os.environ.get("RESUM_ENABLE_GPU") != "1" or not torch.cuda.is_available():
        raise RuntimeError("Explicit RESUM_ENABLE_GPU=1 and one CUDA GPU are required")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This diagnostic requires exactly one visible BF16 GPU")
    torch.cuda.set_device(0)
    torch.manual_seed(314)
    config = Gemma4TextConfig(**COMMON)
    config._attn_implementation = "eager"
    seed_model = Gemma4TextModel(config).to(dtype=torch.bfloat16)
    state = {name: value.detach().clone() for name, value in seed_model.state_dict().items()}
    del seed_model
    # Real Gemma 4 attenuates K with learned RMSNorm weights (~0.12 sliding,
    # ~0.06 full). The random tiny model initializes those weights to 1 and
    # saturates softmax, which makes BF16 comparisons unrepresentative.
    base = Path(__file__).resolve().parents[2] / "models/gemma-4-31b-it"
    weight_map = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    for tiny_layer, pretrained_layer in ((0, 0), (1, 5)):
        for norm in ("q_norm", "k_norm"):
            key = f"model.language_model.layers.{pretrained_layer}.self_attn.{norm}.weight"
            with safe_open(base / weight_map[key], framework="pt", device="cpu") as reader:
                state[f"layers.{tiny_layer}.self_attn.{norm}.weight"] = reader.get_tensor(key)
    ids = torch.randint(3, COMMON["vocab_size"], (1, 1056), device="cuda")
    cotangent = torch.randn((1, 1056, COMMON["hidden_size"]),
                             device="cuda", dtype=torch.float32)
    cases = [("sdpa", torch.bfloat16), ("flex_attention", torch.bfloat16),
             ("eager", torch.bfloat16), ("eager", torch.float32),
             ("sdpa", torch.float32)]
    results = {}
    for backend, dtype in cases:
        label = backend + "_" + str(dtype).split(".")[-1]
        results[label] = run(backend, dtype, state, ids, cotangent)
        print(json.dumps({"event": "case_finished", "case": label,
                          "seconds": results[label]["seconds"],
                          "peak_allocated_mib": results[label]["peak_allocated_mib"]}), flush=True)
    reference = results["eager_float32"]
    metrics = {}
    for label, case in results.items():
        metrics[label] = {"seconds": case["seconds"],
                          "peak_allocated_mib": case["peak_allocated_mib"],
                          "final_vs_fp32_eager": difference(case["output"], reference["output"]),
                          "layers_vs_fp32_eager": {
                              str(i): difference(case["layers"][i], reference["layers"][i])
                              for i in (0, 1)},
                          "q_gradients_vs_fp32_eager": {
                              str(i): difference(case["q_gradients"][i],
                                                 reference["q_gradients"][i])
                              for i in (0, 1)}}
    sdpa = results["sdpa_bfloat16"]
    flex = results["flex_attention_bfloat16"]
    metrics["flex_vs_sdpa_bf16"] = {
        "final": difference(flex["output"], sdpa["output"]),
        "layers": {str(i): difference(flex["layers"][i], sdpa["layers"][i])
                   for i in (0, 1)},
        "q_gradients": {str(i): difference(flex["q_gradients"][i], sdpa["q_gradients"][i])
                        for i in (0, 1)}}
    print(json.dumps({"event": "numerical_diagnostic", "gpu": torch.cuda.get_device_name(),
                      "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "sequence_tokens": 1056, "sliding_window": 1024,
                      "weights": "fixed BF16 tensors; q/k norm weights from BF16 checkpoint layers 0 and 5",
                      "flex_kernel_options": TILES, "metrics": metrics}), flush=True)


if __name__ == "__main__":
    main()
