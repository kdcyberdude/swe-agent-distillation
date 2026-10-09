"""Arithmetic and ABBA checks for banded AV/dQ; no full-training speed claim."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch
from safetensors.torch import load_file
from transformers.models.gemma4 import modeling_gemma4 as gemma


def digest(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def error(reference, candidate):
    a, b = reference.contiguous(), candidate.contiguous()
    mismatch = a.view(torch.int16) != b.view(torch.int16)
    unequal = int(mismatch.sum())
    locations = mismatch.nonzero()[:16].tolist()
    examples = [{"index": index, "reference": float(a[tuple(index)]), "candidate": float(b[tuple(index)]),
                 "reference_bits": int(a.view(torch.int16)[tuple(index)]) & 65535,
                 "candidate_bits": int(b.view(torch.int16)[tuple(index)]) & 65535} for index in locations]
    x, y = a.double(), b.double()
    return {"raw_bytes_exact": unequal == 0, "unequal_bf16_elements": unequal,
            "elements": a.numel(), "relative_l2": float((x - y).square().sum().sqrt() / x.square().sum().sqrt()),
            "max_absolute": float((x - y).abs().max()), "finite": bool(torch.isfinite(b).all()),
            "mismatch_examples": examples}


def real_case(directory, crop_tokens=None):
    path = directory / "local.safetensors"
    meta = json.loads(path.with_suffix(".json").read_text())
    cpu = load_file(str(path))
    if crop_tokens is not None:
        if not 7168 < crop_tokens <= cpu["query"].shape[-2]:
            raise ValueError("Real crop must fit the captured qualified 7–8k local case")
        for name in ("query", "key", "value"):
            cpu[name] = cpu[name][..., :crop_tokens, :]
        cpu["mask"] = cpu["mask"][..., :crop_tokens, :crop_tokens]
        cpu["upstream_gradient"] = cpu["upstream_gradient"][:, :crop_tokens]
    tensors = {}
    for name in ("query", "key", "value"):
        tensors[name] = torch.empty_strided(cpu[name].shape, meta["strides"][name],
                                           device="cuda", dtype=cpu[name].dtype)
        tensors[name].copy_(cpu[name])
    q, k, v = (tensors[n] for n in ("query", "key", "value"))
    keys, values = gemma.repeat_kv(k, 8), gemma.repeat_kv(v, 8)
    scores = torch.matmul(q, keys.transpose(-1, -2))
    probability32 = torch.softmax((scores + cpu["mask"].to("cuda")).float(), -1)
    del scores
    probability16 = probability32.to(torch.bfloat16)
    upstream = cpu["upstream_gradient"].to("cuda").transpose(1, 2)
    probability_gradient = torch.matmul(upstream, values.transpose(-1, -2))
    score_gradient = torch._softmax_backward_data(probability_gradient.float(), probability32,
                                                  -1, torch.float32).to(torch.bfloat16)
    captured_output = cpu["output"][:, :q.shape[-2]].transpose(1, 2)[0].to("cuda")
    capture_check = error(captured_output, torch.matmul(probability16, values)[0])
    return {"kind": "cropped_captured_local" if crop_tokens else "captured_local",
            "tokens": q.shape[-2], "metadata": meta,
            "derivation": {"crop_tokens": crop_tokens, "scope": "Original real vectors/upstream and strides; crop changes reduction length. No freshly captured odd-length training claim."},
            "captured_output_reference_check": capture_check,
            "evidence": [digest(path), digest(path.with_suffix(".json"))],
            "AV": (probability16[0], values[0]), "dQ": (score_gradient[0], keys[0])}


def synthetic_case(tokens):
    # Keep original interleaved Q stride and GQA KV stride; finite dense
    # references contain exact band zeros, including negative dS zeros.
    generator = torch.Generator(device="cuda").manual_seed(91417)
    q = torch.empty_strided((1, 8, tokens, 256), (8 * tokens * 256, 256, 2048, 1),
                           device="cuda", dtype=torch.bfloat16)
    q.copy_(torch.randn(q.shape, generator=generator, device="cuda", dtype=torch.bfloat16))
    k, v = [torch.randn((1, 1, tokens, 256), generator=generator,
                        device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    keys, values = gemma.repeat_kv(k, 8)[0], gemma.repeat_kv(v, 8)[0]
    matrix = torch.zeros((8, tokens, tokens), device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(tokens, device="cuda")[:, None]
    cols = rows - torch.arange(512, device="cuda")[None, :]
    samples = torch.rand((8, tokens, 512), generator=generator, device="cuda").to(torch.bfloat16)
    valid = cols >= 0
    selected_rows, selected_cols = rows.expand_as(cols)[valid], cols[valid]
    matrix[:, selected_rows, selected_cols] = samples[:, valid]
    av = matrix
    ds = torch.zeros_like(av)
    ds[:, :, ::2] = -0.
    ds[:, selected_rows, selected_cols] = torch.randn(samples.shape, generator=generator,
        device="cuda", dtype=torch.bfloat16)[:, valid]
    return {"kind": "synthetic_finite_band", "tokens": tokens, "seed": 91417,
            "metadata": {"query_stride": list(q.stride()), "key_stride": list(k.stride()),
                         "scope": "Finite contraction tensors; no model probability/quality claim"},
            "AV": (av, values), "dQ": (ds, keys)}


def band(matrix, operand, width, alignment, leading_dimension, prefix_halo=0):
    heads, tokens, _ = matrix.shape
    blocks = (tokens + 63) // 64
    origins = ((torch.arange(blocks, device="cuda") * 64 - 512 - prefix_halo) // alignment) * alignment
    if prefix_halo:
        origins = origins.clamp_min(0)
    rows = torch.arange(blocks, device="cuda")[:, None] * 64 + torch.arange(64, device="cuda")[None]
    cols = origins[:, None] + torch.arange(width, device="cuda")[None]
    valid = ((rows[:, :, None] < tokens) & (cols[:, None] >= 0) & (cols[:, None] < tokens))
    compact = matrix[:, rows.clamp_max(tokens - 1)[:, :, None], cols.clamp(0, tokens - 1)[:, None]]
    compact = compact.masked_fill(~valid[None], 0.)
    if leading_dimension == "original":
        storage = torch.empty_strided(compact.shape,
            (blocks * 64 * tokens, 64 * tokens, tokens, 1), device="cuda", dtype=matrix.dtype)
        storage.copy_(compact)
        compact = storage
    compact_operand = operand[:, cols.clamp(0, tokens - 1)]
    compact_operand = compact_operand.masked_fill(((cols < 0) | (cols >= tokens))[None, :, :, None], 0.)
    return compact, compact_operand


def timed(function):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    output = function()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop), output


def benchmark(case, operation, repeats):
    matrix, operand = case[operation]
    tokens = case["tokens"]
    reference = lambda: torch.bmm(matrix, operand)
    _, expected = timed(reference)
    specifications = [("full_K_row_tiles", tokens, 1, "original")]
    specifications += [("band577", 577, 64, "compact")]
    for alignment in (32, 64, 128, 256):
        base = 512 + max(64, alignment)
        width = base + (tokens - base) % alignment
        specifications.append((f"residue{alignment}", width, alignment, "compact"))
    specifications.append(("residue256_original_ld", specifications[-1][1], 256, "original"))
    for alignment in (32, 64, 128, 256):
        base = 512 + max(64, alignment) + alignment
        width = base + (tokens - base) % alignment
        specifications.append((f"clamped_halo{alignment}", width, alignment, "compact"))
    results = []
    for name, width, alignment, leading_dimension in specifications:
        prefix_halo = alignment if name.startswith("clamped_halo") else 0
        if name == "full_K_row_tiles":
            candidate = lambda: torch.cat([torch.bmm(matrix[:, begin:begin + 64], operand)
                                           for begin in range(0, tokens, 64)], dim=1)
            packing_ms = 0.
            compact = compact_operand = None
        else:
            packing_ms, (compact, compact_operand) = timed(lambda: band(matrix, operand, width,
                                                                         alignment, leading_dimension, prefix_halo))
            candidate = lambda: torch.matmul(compact, compact_operand).reshape(8, -1, 256)[:, :tokens]
        _, actual = timed(candidate)
        check = error(expected, actual)
        del actual
        rows = []
        for _ in range(repeats):
            for label, function in (("dense", reference), (name, candidate), (name, candidate), ("dense", reference)):
                milliseconds, output = timed(function)
                rows.append({"implementation": label, "milliseconds": milliseconds})
                del output
        medians = {label: statistics.median(r["milliseconds"] for r in rows if r["implementation"] == label)
                   for label in ("dense", name)}
        results.append({"name": name, "width": width, "origin_alignment": alignment,
            "clamped_origin_prefix_halo": prefix_halo,
            "row_leading_dimension": leading_dimension, "comparisons": check, "rows": rows,
            "median_ms": medians, "core_speedup": medians["dense"] / medians[name],
            "one_time_packing_ms": packing_ms,
            "limits": "Core timing excludes extraction/storage packing; full-K control includes Python launch/cat costs"})
        print(json.dumps({"case": case["kind"], "operation": operation, **results[-1]}), flush=True)
        del compact, compact_operand
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-tokens", type=int, default=7593)
    parser.add_argument("--real-crop-tokens", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = {"scope": "AV/dQ raw-byte contraction attribution; unchanged native dK/dV/GQA required. No training or general exactness claim.",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "device_capability": list(torch.cuda.get_device_capability()),
        "source": [digest(Path(__file__)), digest(Path(gemma.__file__))],
        "primary_sources": ["https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html",
                            "https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility",
                            "https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/transform/threadblock/predicated_tile_access_iterator.h"],
        "hypothesis": "Retain original K residue and globally aligned tile origins while skipping masked-zero tiles. Matching kernel family alone does not prove accumulation identity.",
        "results": []}
    preparations = [lambda: real_case(args.cases)]
    if args.real_crop_tokens:
        preparations.append(lambda: real_case(args.cases, args.real_crop_tokens))
    preparations.append(lambda: synthetic_case(args.synthetic_tokens))
    for prepare in preparations:
        torch.cuda.reset_peak_memory_stats()
        case = prepare()
        result = {key: value for key, value in case.items() if key not in ("AV", "dQ")}
        result["contractions"] = {operation: benchmark(case, operation, args.repeats) for operation in ("AV", "dQ")}
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["results"].append(result)
        (args.output / "contraction-probe.json").write_text(json.dumps(report, indent=2) + "\n")
        del case
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
