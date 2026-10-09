"""Check full dense VJP bytes from compact local probabilities on all 8k lengths."""
import argparse
import json
from pathlib import Path

import torch
from softmax_backward import extension as dense_extension
from window_softmax import extension as probability_extension
from window_vjp import extension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(41)
    candidate, dense, probability = extension(), dense_extension(), probability_extension()
    cases = []
    for tokens in (7682, 7437, 7892, 7454, 7593, 8126):
        blocks = (tokens + 63) // 64
        origin = torch.arange(blocks, device="cuda")[:, None] * 64
        rows = origin + torch.arange(64, device="cuda")[None, :]
        keys = origin - 512 + torch.arange(577, device="cuda")[None, :]
        allowed = ((keys[:, None, :] >= 0) & (keys[:, None, :] < tokens)
                   & (keys[:, None, :] <= rows[:, :, None])
                   & (keys[:, None, :] > rows[:, :, None] - 512))
        mask = torch.zeros(blocks, 64, 577, dtype=torch.bfloat16, device="cuda")
        mask.masked_fill_(~allowed, torch.finfo(torch.bfloat16).min)
        for scale in (1., 10., 50.):
            scores = (torch.randn(1, 8, blocks, 64, 577, device="cuda") * scale).to(torch.bfloat16)
            packed, half = probability.forward(scores, mask, tokens)
            full, full_half = probability.unpack(packed, tokens)
            del scores, half, full_half
            for kind in ("random", "mixed_signed_zero"):
                gradient = torch.randn(1, 8, tokens, tokens, dtype=torch.bfloat16, device="cuda")
                if kind == "mixed_signed_zero":
                    gradient.zero_()
                    gradient[..., ::2] = -0.
                reference = dense.backward(full, gradient)
                result = candidate.backward(packed, gradient)
                exact = torch.equal(reference.view(torch.uint8), result.view(torch.uint8))
                cases.append({"tokens": tokens, "score_scale": scale, "gradient": kind,
                    "dense_elements": result.numel(), "exact_bytes": exact, "finite": bool(result.isfinite().all()),
                    "unequal_bf16_bytes": int(reference.view(torch.int16).ne(result.view(torch.int16)).sum())})
                if scale == 1. and kind == "random":
                    native = torch.ops.aten._softmax_backward_data(gradient.float(), full, -1, torch.float32).to(torch.bfloat16)
                    cases[-1]["native_pytorch_exact_bytes"] = torch.equal(native.view(torch.uint8), result.view(torch.uint8))
                    del native
                del gradient, reference, result
            del packed, full
            torch.cuda.empty_cache()
    report = {"scope": "Every dense score-gradient byte for eight heads and all six 7–8k fixture lengths; three probability scales, random and mixed signed-zero upstream gradients. Native PyTorch also checked for every length at scale one.",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cases": cases,
        "all_exact": all(c["exact_bytes"] and c["finite"] and c.get("native_pytorch_exact_bytes", True) for c in cases)}
    (args.output / "window-vjp-probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_exact": report["all_exact"], "cases": len(cases),
        "failed": [c for c in cases if not c["exact_bytes"] or not c.get("native_pytorch_exact_bytes", True)]}, indent=2))
    if not report["all_exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
