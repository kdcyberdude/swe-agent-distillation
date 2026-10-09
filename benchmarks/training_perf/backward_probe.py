"""Verify reduction order for every fixture length, alignment and saturation case."""
import argparse
import json
from pathlib import Path

import torch
from softmax_backward import extension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(17)
    kernel = extension()
    rows = []
    lengths = [1434, 1924, 1847, 1225, 1627, 1524, 7682, 7437, 7892, 7454, 7593, 8126]
    for length in lengths:
        for scale in [1., 10., 50.]:
            scores = (torch.randn(256, length, device="cuda") * scale).to(torch.bfloat16)
            probability = torch.softmax(scores.float(), dim=-1)
            gradient = torch.randn_like(scores)
            reference = torch.ops.aten._softmax_backward_data(gradient.float(), probability, -1,
                                                            torch.float32).to(torch.bfloat16)
            result = kernel.backward(probability, gradient)
            row = {"length": length, "score_scale": scale, "exact": torch.equal(reference.view(torch.uint8), result.view(torch.uint8)),
                   "finite": bool(result.isfinite().all()),
                   "max_absolute_error": float((reference.float() - result.float()).abs().max()),
                   "unequal_values": int((reference != result).sum()), "values": result.numel()}
            rows.append(row)
    report = {"scope": "256 independent rows per fixture length, three score scales; includes every row alignment modulo 16 bytes, diffuse and saturated softmax",
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "all_exact": all(r["exact"] and r["finite"] for r in rows), "cases": rows}
    (args.output / "backward-probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_exact": report["all_exact"], "cases": len(rows), "failed": [r for r in rows if not r["exact"]]}, indent=2))
    if not report["all_exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
