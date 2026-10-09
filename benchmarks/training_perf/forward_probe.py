"""Check the exact fused mask/softmax for all long fixture lengths and masks."""
import argparse
import json
from pathlib import Path

import torch
from softmax_backward import extension


def same_bytes(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(19)
    kernel = extension()
    rows = []
    for n in [7682, 7437, 7892, 7454, 7593, 8126]:
        for scale in [1., 10., 50.]:
            scores = (torch.randn(2, 8, 16, n, device="cuda") * scale).to(torch.bfloat16)
            for kind in ["global", "local", "per_head", "none"]:
                query = torch.arange(n - 16, n, device="cuda")[:, None]
                key = torch.arange(n, device="cuda")[None, :]
                allowed = key <= query
                if kind == "local":
                    allowed = allowed & (key > query - 512)
                mask = torch.zeros(2, 1, 16, n, device="cuda", dtype=torch.bfloat16)
                mask.masked_fill_(~allowed, torch.finfo(torch.bfloat16).min)
                if kind == "per_head":
                    mask = mask.expand_as(scores).clone()
                    mask[:, 1, :, ::2] = torch.finfo(torch.bfloat16).min
                if kind == "none":
                    mask = None
                reference = torch.softmax((scores + mask if mask is not None else scores).float(), dim=-1)
                if args.recompute:
                    probability = None
                    probability16 = kernel.forward_recompute(scores, mask)
                else:
                    probability, probability16 = kernel.forward(scores, mask)
                gradient = torch.randn_like(scores)
                expected = torch.ops.aten._softmax_backward_data(gradient.float(), reference, -1,
                                                               torch.float32).to(torch.bfloat16)
                actual = kernel.backward_recompute(scores, mask, gradient) if args.recompute else kernel.backward(probability, gradient)
                row = {"length": n, "score_scale": scale, "mask": kind,
                       "fp32_probabilities_exact": same_bytes(reference, probability) if probability is not None else None,
                       "bf16_probabilities_exact": same_bytes(reference.to(torch.bfloat16), probability16),
                       "bf16_vjp_exact": same_bytes(expected, actual),
                       "fp32_max_absolute_error": float((reference - probability).abs().max()) if probability is not None else None}
                rows.append(row)
    report = {"scope": "Two batches, eight heads, 16 query rows per long fixture length; three score scales and four mask layouts",
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "recompute": args.recompute, "cases": rows,
              "all_exact": all(r["fp32_probabilities_exact"] is not False and r["bf16_probabilities_exact"] and r["bf16_vjp_exact"] for r in rows)}
    (args.output / "forward-probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_exact": report["all_exact"], "cases": len(rows),
                      "failed": [r for r in rows if not (r["fp32_probabilities_exact"] is not False and r["bf16_probabilities_exact"] and r["bf16_vjp_exact"])]}, indent=2))
    if not report["all_exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
