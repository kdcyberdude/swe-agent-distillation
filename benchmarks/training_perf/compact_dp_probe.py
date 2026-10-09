"""Check compact-dP reduction values and disclose changed intermediate zero signs."""
import argparse
import json
from pathlib import Path

import torch
from window_softmax import extension as probability_extension
from window_vjp import extension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(43)
    kernel, probability = extension(), probability_extension()
    cases = []
    for tokens in (7682, 7437, 7892, 7454, 7593, 8126):
        blocks = (tokens + 63) // 64
        origins = torch.arange(blocks, device="cuda")[:, None] * 64
        rows = origins + torch.arange(64, device="cuda")[None, :]
        keys = origins - 512 + torch.arange(577, device="cuda")[None, :]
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
                local = gradient[:, :, rows.clamp_max(tokens - 1)[:, :, None],
                    keys.clamp(0, tokens - 1)[:, None, :]].contiguous()
                reference = torch.ops.aten._softmax_backward_data(gradient.float(), full, -1, torch.float32).to(torch.bfloat16)
                result = kernel.backward_packed(packed, local, tokens)
                cases.append({"tokens": tokens, "score_scale": scale, "gradient": kind,
                    "dense_elements": result.numel(), "equal_values": torch.equal(reference, result),
                    "finite": bool(result.isfinite().all()),
                    "unequal_bf16_bytes": int(reference.view(torch.int16).ne(result.view(torch.int16)).sum())})
                del gradient, local, reference, result
            del packed, full
            torch.cuda.empty_cache()
    report = {"scope": "Every dense score-gradient value compared with native PyTorch for eight heads and all six retained 7–8k lengths; three probability scales and random/mixed signed-zero upstream gradients. Compact dP canonicalizes outside-band score-gradient zeros: byte differences are disclosed. Complete attention/training gradients need separate byte comparisons. Finite-input diagnostic only; nonfinite propagation is not qualified.",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cases": cases,
        "all_equal_values": all(c["equal_values"] and c["finite"] for c in cases)}
    with (args.output / "compact-dp-probe.json").open("x") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_equal_values": report["all_equal_values"], "cases": len(cases),
        "intermediate_unequal_bf16_bytes": sum(c["unequal_bf16_bytes"] for c in cases),
        "failed": [c for c in cases if not c["equal_values"] or not c["finite"]]}, indent=2))
    if not report["all_equal_values"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
