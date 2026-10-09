"""Verify packed FP32 probabilities against full reference row reductions."""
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(29)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    kernel = extension()
    cases = []
    for tokens in (7682, 7437, 7892, 7454, 7593, 8126):
        blocks = (tokens + 63) // 64
        origin = torch.arange(blocks, device="cuda")[:, None] * 64
        query = origin + torch.arange(64, device="cuda")[None, :]
        keys = origin - 512 + torch.arange(577, device="cuda")[None, :]
        selected = torch.cat((torch.arange(64, device="cuda"),
                              torch.arange((blocks - 1) * 64, tokens, device="cuda")))
        kselected = keys.repeat_interleave(64, 0)[selected]
        r, col = torch.where((kselected >= 0) & (kselected < tokens))
        for scale in (1., 10., 50.):
            scores = (torch.randn(1, 8, blocks, 64, 577, device="cuda") * scale).to(torch.bfloat16)
            for kind in ("window", "window_even_keys"):
                allowed = ((keys[:, None, :] >= 0) & (keys[:, None, :] < tokens)
                           & (keys[:, None, :] <= query[:, :, None])
                           & (keys[:, None, :] > query[:, :, None] - 512))
                if kind == "window_even_keys":
                    allowed &= keys[:, None, :] % 2 == 0
                mask = torch.zeros(blocks, 64, 577, dtype=torch.bfloat16, device="cuda")
                mask.masked_fill_(~allowed, torch.finfo(torch.bfloat16).min)
                p32, p16 = kernel.forward(scores, mask, tokens)
                reference_scores = torch.full((8, len(selected), tokens), torch.finfo(torch.bfloat16).min,
                                              dtype=torch.bfloat16, device="cuda")
                rows = (scores + mask).reshape(8, blocks * 64, 577)[:, selected]
                reference_scores[:, r, kselected[r, col]] = rows[:, r, col]
                reference = torch.softmax(reference_scores.float(), -1)
                expected = reference[:, r, kselected[r, col]]
                actual32 = p32.reshape(8, blocks * 64, 577)[:, selected][:, r, col]
                actual16 = p16.reshape(8, blocks * 64, 577)[:, selected][:, r, col]
                cases.append({"tokens": tokens, "score_scale": scale, "mask": kind,
                              "sampled_query_rows": len(selected), "fp32_exact": same(expected, actual32),
                              "bf16_exact": same(expected.to(torch.bfloat16), actual16)})
                del p32, p16, reference_scores, rows, reference, expected, actual32, actual16, mask
            del scores
    path = args.cases / "local.safetensors"
    meta = json.loads(path.with_suffix(".json").read_text())
    cpu = load_file(str(path))
    query, key, value = [torch.empty_strided(cpu[name].shape, meta["strides"][name],
                           dtype=torch.bfloat16, device="cuda").copy_(cpu[name]) for name in ("query", "key", "value")]
    mask = cpu["mask"].to("cuda")
    scores, _, local_mask, _ = packed(query, key, value, mask, 577)
    p32, _ = kernel.forward(scores.contiguous(), local_mask.contiguous(), query.shape[-2])
    actual, half = kernel.unpack(p32, query.shape[-2])
    reference = torch.softmax((torch.matmul(query, repeat_kv(key, 8).transpose(-1, -2)) + mask).float(), -1)
    exact, half_exact, maximum = True, True, 0.
    for i in range(0, query.shape[-2], 128):
        a, b = reference[:, :, i:i + 128], actual[:, :, i:i + 128]
        exact &= same(a, b)
        half_exact &= same(a.to(torch.bfloat16), half[:, :, i:i + 128])
        maximum = max(maximum, float((a - b).abs().max()))
    real = {"case_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "fp32_probabilities_exact": exact, "bf16_probabilities_exact": half_exact,
            "fp32_max_absolute_error": maximum, "rows": query.shape[-2]}
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "scope": "Packed 577-key rows using global key positions in the original 1024-thread softmax reduction. Synthetic tests cover first and final query tiles; the captured local case checks every full row and unpacked zero.",
              "cases": cases, "real_case": real,
              "all_exact": all(c["fp32_exact"] and c["bf16_exact"] for c in cases) and exact and half_exact}
    (args.output / "window-probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_exact": report["all_exact"], "cases": len(cases), "real_case": real,
                      "failed": [c for c in cases if not (c["fp32_exact"] and c["bf16_exact"])]}, indent=2))
    if not report["all_exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
