"""One-GPU, real-weight two-layer parity gate for the proposed final norm.

This is deliberately separate from the six-rank trainer and makes no 32k fit
claim. Run only after the QAT service releases the requested GPU.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "benchmarks" / "patches"))

from resum_training import BASE, FLEX_KERNEL_OPTIONS, parity_metrics, selected_logprobs
from resum_saved_tensor_8k import load_two_real_layers, measured_save_on_cpu, host_available_gib
from resum_final_norm_candidate import CheckpointedFinalNorm


def run(model, head, ids, positions, min_host_available_gib):
    model.zero_grad(set_to_none=True)
    stats = {}
    torch.cuda.reset_peak_memory_stats()
    with measured_save_on_cpu(stats, min_host_available_gib=min_host_available_gib):
        hidden = model(input_ids=ids.unsqueeze(0), use_cache=False,
                       kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state.squeeze(0)
        logprobs = selected_logprobs(
            hidden, head, ids, positions, chunk_size=128,
            softcap=model.config.final_logit_softcapping)
    torch.cuda.synchronize()
    forward_saved_gib = stats["cuda_bytes"] / 2**30
    loss = -logprobs.float().mean()
    loss.backward()
    torch.cuda.synchronize()
    gradients = {name: param.grad.detach().float().clone()
                 for name, param in model.named_parameters()
                 if name.endswith("lora_B.weight") and param.grad is not None}
    if not gradients or any(not torch.isfinite(g).all() for g in gradients.values()):
        raise RuntimeError("Missing or nonfinite LoRA gradients")
    return {"hidden": hidden.detach().float().clone(),
            "logprobs": logprobs.detach().float().clone(),
            "gradients": gradients,
            "saved_gib": forward_saved_gib,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--sequence-tokens", type=int, default=1056, choices=(1056, 8192))
    parser.add_argument("--min-host-available-gib", type=float, default=32)
    args = parser.parse_args()
    if os.environ.get("RESUM_ENABLE_GPU") != "1":
        raise RuntimeError("Set RESUM_ENABLE_GPU=1 explicitly")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("Expose only the requested physical GPU")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Exactly one BF16 CUDA GPU is required")
    if host_available_gib() < args.min_host_available_gib + 16:
        raise RuntimeError("Host memory headroom is insufficient before model load")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.5, 0)
    torch.manual_seed(991)
    model, head = load_two_real_layers(args.base, torch.device("cuda", 0))
    ids = torch.randint(10, model.config.vocab_size - 10,
                        (args.sequence_tokens,), device="cuda")
    ids[0] = 2
    positions = torch.arange(args.sequence_tokens - 256, args.sequence_tokens, device="cuda")
    baseline = run(model, head, ids, positions, args.min_host_available_gib)
    original_norm = model.norm
    candidate_norm = CheckpointedFinalNorm(model.config.hidden_size,
                                           eps=model.config.rms_norm_eps).to("cuda", dtype=torch.bfloat16)
    candidate_norm.weight = original_norm.weight
    model.norm = candidate_norm
    candidate = run(model, head, ids, positions, args.min_host_available_gib)
    comparisons = {"hidden": parity_metrics(candidate["hidden"], baseline["hidden"]),
                   "logprobs": parity_metrics(candidate["logprobs"], baseline["logprobs"])}
    if candidate["gradients"].keys() != baseline["gradients"].keys():
        raise RuntimeError("LoRA gradient key mismatch")
    comparisons["lora_B_gradients"] = {
        name: parity_metrics(candidate["gradients"][name], baseline["gradients"][name])
        for name in baseline["gradients"]}
    print(json.dumps({"event": "final_norm_actual_checkpoint_parity",
                      "checkpoint_layers": [0, 5], "sequence_tokens": args.sequence_tokens,
                      "saved_gib": {"baseline": baseline["saved_gib"],
                                    "candidate": candidate["saved_gib"]},
                      "peak_reserved_gib": {"baseline": baseline["peak_reserved_gib"],
                                            "candidate": candidate["peak_reserved_gib"]},
                      "comparisons": comparisons, "synthetic": True,
                      "full_model_32k_fit": "unverified"}), flush=True)
    if any(item["relative_l2"] > 1e-5 or item["cosine"] < 0.99999
           for item in [*comparisons.values()][:2]):
        raise RuntimeError("Final-norm checkpoint changed forward outputs")
    if any(item["relative_l2"] > 1e-5 or item["cosine"] < 0.99999
           for item in comparisons["lora_B_gradients"].values()):
        raise RuntimeError("Final-norm checkpoint changed LoRA gradients")
    if candidate["saved_gib"] >= baseline["saved_gib"]:
        raise RuntimeError("Final-norm checkpoint did not reduce saved tensors")


if __name__ == "__main__":
    main()
