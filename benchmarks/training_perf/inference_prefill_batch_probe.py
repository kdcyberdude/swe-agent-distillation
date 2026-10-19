"""Screen native GEMM batch-shape changes on retained E2B model activations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from inference_bench import ROOT, MODELS, write
from mirage_projection import errors, fp64_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    for name, expected in spec["pins"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Retained activation input changed")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 6 or any(not u.startswith("GPU-") for u in devices):
        raise ValueError("Reserve GPUs0–5 through the queue")
    import torch
    from safetensors import safe_open
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = next((ROOT / "models" / MODELS[0]).glob("*.safetensors"))
    rows = []
    with safe_open(checkpoint, framework="pt", device="cpu") as source:
        for item in spec["operations"]:
            weight = torch.cat([source.get_tensor(k) for k in item["checkpoint_keys"]])
            digest = hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest()
            if digest != item["weight_sha256"] or weight.dtype != torch.bfloat16:
                raise ValueError("Checkpoint does not match retained model projection")
            x_cpu = torch.load(item["activation"], map_location="cpu", weights_only=True)["x"]
            for physical, target in ((0, 120), (2, 89)):
                torch.cuda.set_device(physical)
                prop = torch.cuda.get_device_properties(physical)
                if prop.major * 10 + prop.minor != target:
                    raise ValueError("Unexpected GPU architecture")
                x, w = x_cpu.cuda(), weight.cuda()
                vector = x @ w.t()
                batched = (x.repeat(2048, 1) @ w.t())[-1:]
                reference = fp64_reference(x, w)
                native_error, compact_error = errors(batched, reference), errors(vector, reference)
                passed = all(math.isfinite(e["relative_l2"]) and math.isfinite(e["max_error_over_reference_rms"])
                             and e["relative_l2"] <= .01 and e["max_error_over_reference_rms"] <= .1
                             for e in (native_error, compact_error))
                name = f"gpu{physical}_{item['name']}"
                torch.save({"x": x_cpu, "native_batch2048": batched.cpu(),
                            "compact_batch1": vector.cpu(), "reference": reference.cpu()}, args.output / f"{name}.pt")
                rows.append({"name": name, "target": target, "weight_sha256": digest,
                    "native_batch2048_error": native_error, "compact_batch1_error": compact_error,
                    "bf16_mismatches": int((batched != vector).sum()), "passed": passed})
                write(args.output / "results.json", rows)
                if not passed:
                    raise ValueError("Native batch-shape operation screen failed")
    write(args.output / "completion.json", {"completed": True, "numerical_screen_passed": True,
          "torch": torch.__version__, "scope": "Native B2048 vsB1 GEMM on identical represented model activations/weights. "
                   "Operation evidence only; no full-model first-divergence isolation or quality promotion."})


if __name__ == "__main__":
    main()
