"""Screen Mirage on the checkpoint's BF16 MTP fusion projection only.

Target/draft FP8 layers stay untouched. This is an operation experiment, never
a model replacement or a quality qualification.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import site
import sys

from inference_bench import sha, write
from mirage_projection import errors, fp64_reference
from mirage_projection_tune import projection, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if sha(Path(spec["baseline_audit"])) != spec["baseline_audit_sha256"]:
        raise ValueError("Complete and pin the Qwen baseline first")
    runtime = json.loads(Path(spec["mirage_runtime"]).read_text())
    for name, digest in runtime["pins"].items():
        if sha(Path(name)) != digest:
            raise ValueError(f"Mirage runtime changed: {name}")
    # Import baseline Torch before adding isolated Mirage/z3 dependencies.
    import torch
    from safetensors import safe_open
    os.environ["PATH"] = runtime["cuda_bin"] + os.pathsep + os.environ["PATH"]
    sys.path[:0] = runtime["torch_site"].split(os.pathsep)
    site.addsitedir(runtime["torch_site"].split(os.pathsep)[0])
    import mirage as mi
    checkpoint = Path(spec["mtp_weights"])
    if sha(checkpoint) != spec["mtp_weights_sha256"]:
        raise ValueError("Original MTP checkpoint changed")
    with safe_open(checkpoint, framework="pt", device="cpu") as tensors:
        weight = tensors.get_tensor("mtp.fc.weight")
    if weight.dtype != torch.bfloat16 or weight.shape != (5120, 10240):
        raise ValueError("Only the original unquantized BF16 MTP FC is eligible")
    device = "cpu"
    if not args.compile_only:
        if os.environ["CUDA_VISIBLE_DEVICES"].split(",") != spec["gpu_uuids"]:
            raise ValueError("Reserve physical0–5 and exclude GPU6")
        torch.cuda.set_device(5)
        if torch.cuda.get_device_capability(5) != (12, 0):
            raise ValueError("The last MTP stage must be the pinned5090")
        device = "cuda:5"
    weight = weight.to(device)
    torch.manual_seed(42)
    x = torch.randn(1, 10240, dtype=torch.bfloat16, device=device)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    reference = fp64_reference(x, weight) if not args.compile_only else None
    native = x @ weight.t() if not args.compile_only else None
    if not args.compile_only:
        torch.save({"x": x.cpu(), "native": native.cpu(), "reference": reference.cpu()},
                   args.output / "represented_inputs.pt")
    for tile_n, tile_k in ((64, 128), (32, 256), (16, 512), (8, 512), (8, 1024)):
        graph = projection(mi, 10240, 5120, tile_n, tile_k)
        compiled = graph.compile(inputs=[x, weight.t()], target_cc=120)
        if compiled is None or not graph.valid_kernels() or "F32BF16BF16F32" not in compiled["code"]:
            raise ValueError("Require a valid BF16/FP32-accumulating projection")
        (args.output / f"n{tile_n}_k{tile_k}.cu").write_text(compiled["code"])
        row = {"tile_n": tile_n, "tile_k": tile_k, "shared_bytes": compiled["max_smem_size"],
               "gpu_executed": not args.compile_only}
        if not args.compile_only:
            candidate = graph(inputs=[x, weight.t()])[0]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                changed = graph(inputs=[-x.clone(), weight.t()])[0]
            stream.synchronize()
            row.update(native_error=errors(native, reference),
                       candidate_error=errors(candidate, reference),
                       fresh_stream_error=errors(changed, -reference))
            row["operation_screen_passed"] = all(
                row[key]["relative_l2"] <= .01 and row[key]["max_error_over_reference_rms"] <= .1
                for key in ("native_error", "candidate_error", "fresh_stream_error"))
            torch.save({"candidate": candidate.cpu(), "fresh_stream": changed.cpu()},
                       args.output / f"n{tile_n}_k{tile_k}.pt")
            if row["operation_screen_passed"]:
                for name, function in (("native", lambda: x @ weight.t()),
                                       ("mirage", lambda: graph(inputs=[x, weight.t()]))):
                    row[f"{name}_hot_us"] = timing(torch, function)
                    row[f"{name}_cold_us"] = timing(torch, function, cold=True)
        rows.append(row)
        write(args.output / "results.json", rows)
        print(json.dumps(row), flush=True)
    write(args.output / "completion.json", {"completed": True, "compile_only": args.compile_only,
        "checkpoint_sha256": spec["mtp_weights_sha256"], "promoted": False,
        "scope": "Original BF16 MTP FC weights with synthetic represented BF16 inputs; "
                 "not actual model activations, full-model timing or quality evidence."})


if __name__ == "__main__":
    main()
