"""Attribute tiled local probability-gradient arithmetic on real upstream data."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.models.gemma4.modeling_gemma4 import repeat_kv
from window_attention import packed_gradient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = args.cases / "local.safetensors"
    cpu = load_file(str(path))
    meta = json.loads(path.with_suffix(".json").read_text())
    value = torch.empty_strided(cpu["value"].shape, meta["strides"]["value"],
        device="cuda", dtype=torch.bfloat16).copy_(cpu["value"])
    gradient = cpu["upstream_gradient"].to("cuda").transpose(1, 2)
    tokens = value.shape[-2]
    candidate = packed_gradient(gradient, value)
    reference = torch.matmul(gradient, repeat_kv(value, 8).transpose(-1, -2))
    blocks = candidate.shape[2]
    origins = torch.arange(blocks, device="cuda")[:, None] * 64
    rows = origins + torch.arange(64, device="cuda")[None, :]
    keys = origins - 512 + torch.arange(577, device="cuda")[None, :]
    allowed = ((rows[:, :, None] < tokens) & (keys[:, None, :] >= 0)
        & (keys[:, None, :] < tokens) & (keys[:, None, :] <= rows[:, :, None])
        & (keys[:, None, :] > rows[:, :, None] - 512))
    tiled_reference = reference[:, :, rows.clamp_max(tokens - 1)[:, :, None],
        keys.clamp(0, tokens - 1)[:, None, :]]
    count, unequal, maximum = 0, 0, 0.
    for head in range(8):
        a, b = tiled_reference[0, head][allowed], candidate[0, head][allowed]
        count += a.numel()
        unequal += int(a.contiguous().view(torch.int16).ne(b.contiguous().view(torch.int16)).sum())
        maximum = max(maximum, float((a.float() - b.float()).abs().max()))
    report = {"scope": "Captured first-local upstream gradient and value, every allowed local dP entry; component attribution only",
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__, "case_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokens": tokens, "gradient_strides": list(gradient.stride()),
        "tiled_probability_gradient": {"allowed_values": count, "unequal_values": unequal,
            "exact": unequal == 0, "max_absolute_error": maximum}}
    with (args.output / "dp-probe.json").open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
