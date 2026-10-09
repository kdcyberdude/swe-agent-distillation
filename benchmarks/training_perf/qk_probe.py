"""Separate tiled QK arithmetic from packed softmax on a captured local case."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.models.gemma4.modeling_gemma4 import repeat_kv

from window_attention import packed
from window_softmax import extension


def same(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = args.cases / "local.safetensors"
    meta = json.loads(path.with_suffix(".json").read_text())
    cpu = load_file(str(path))
    query, key, value = [torch.empty_strided(cpu[name].shape, meta["strides"][name],
        device="cuda", dtype=torch.bfloat16).copy_(cpu[name]) for name in ("query", "key", "value")]
    mask = cpu["mask"].to("cuda")
    tokens = query.shape[-2]
    scores, _, local_mask, _ = packed(query, key, value, mask, 577)
    dense = torch.matmul(query, repeat_kv(key, 8).transpose(-1, -2))
    blocks = scores.shape[2]
    origin = torch.arange(blocks, device="cuda")[:, None] * 64
    rows = origin + torch.arange(64, device="cuda")[None, :]
    keys = origin - 512 + torch.arange(577, device="cuda")[None, :]
    reference_scores = dense[:, :, rows.clamp_max(tokens - 1)[:, :, None],
                             keys.clamp(0, tokens - 1)[:, None, :]]
    allowed = ((rows[:, :, None] < tokens) & (keys[:, None, :] >= 0)
               & (keys[:, None, :] < tokens) & (local_mask != torch.finfo(torch.bfloat16).min))
    count, unequal, maximum = 0, 0, 0.
    for head in range(8):
        a, b = reference_scores[0, head][allowed], scores[0, head][allowed]
        count += a.numel()
        unequal += int(a.contiguous().view(torch.int16).ne(b.contiguous().view(torch.int16)).sum())
        maximum = max(maximum, float((a.float() - b.float()).abs().max()))
    # Feed the original dense QK results to the packed row kernel: this changes
    # only row storage/reduction, independently of the tiled GEMM arithmetic.
    p32, _ = extension().forward(reference_scores.contiguous(), local_mask.contiguous(), tokens)
    actual, half = extension().unpack(p32, tokens)
    reference = torch.softmax((dense + mask).float(), -1)
    fp32_exact, bf16_exact, row_maximum = True, True, 0.
    for i in range(0, tokens, 128):
        a, b = reference[:, :, i:i + 128], actual[:, :, i:i + 128]
        fp32_exact &= same(a, b)
        bf16_exact &= same(a.to(torch.bfloat16), half[:, :, i:i + 128])
        row_maximum = max(row_maximum, float((a - b).abs().max()))
    report = {"scope": "Captured first-local attention, all allowed QK entries and every probability row; component attribution only",
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__, "case_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokens": tokens, "tiled_qk": {"allowed_scores": count, "unequal_scores": unequal,
            "exact": unequal == 0, "max_absolute_error": maximum},
        "packed_softmax_with_reference_qk": {"fp32_exact": fp32_exact, "bf16_exact": bf16_exact,
            "fp32_max_absolute_error": row_maximum}}
    (args.output / "qk-probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
