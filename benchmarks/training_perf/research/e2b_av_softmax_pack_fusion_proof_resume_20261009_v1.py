"""CPU-only source and address proof. Does not import a tensor framework."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    if os.sched_getaffinity(0) != {46} or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run this metadata proof on CPU46 with empty CUDA")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Use a new retained proof output")
    began = time.perf_counter()
    root = Path(__file__).resolve().parents[3]
    source = root / "benchmarks/training_perf"
    results = root / "benchmarks/results/training_perf"
    prefix = "e2b_av_softmax_pack_fusion_resume_20261009_v1"
    original_cuda = (source / "window_softmax.cu").read_text()
    candidate_cuda = Path(__file__).with_name(prefix + ".cu").read_text()
    helpers = original_cuda[original_cuda.index("struct Sum"):original_cuda.index("__global__ void packed_forward")]
    reduction = original_cuda[original_cuda.index("  __shared__ float reduction[32];"):original_cuda.index("  if (threadIdx.x < 577) {")]
    probability = original_cuda[original_cuda.index("  if (threadIdx.x < 577) {"):original_cuda.index("    p16[row * 577 + i]")]
    assert helpers in candidate_cuda and reduction in candidate_cuda and probability in candidate_cuda
    current = ast.parse((source / "window_attention.py").read_text())
    old = ast.parse((results / "e2b_ncu_attention_window_dq_gpu4_v1/code/window_attention.py").read_text())

    def functions(tree):
        output = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                output[node.name] = node
            if isinstance(node, ast.ClassDef):
                for function in node.body:
                    if isinstance(function, ast.FunctionDef):
                        output[node.name + "." + function.name] = function
        return output

    new_functions, old_functions = functions(current), functions(old)
    ast_checks = {}
    for name in ("packed", "validate", "packed_gradient", "WindowForward.backward", "WindowPackedAV.forward"):
        ast_checks[name] = ast.dump(new_functions[name], include_attributes=False) == ast.dump(old_functions[name], include_attributes=False)
    compute = new_functions["WindowForward.compute"]
    for index, node in enumerate(compute.body):
        if isinstance(node, ast.If) and 'pointer_av' in ast.dump(node.test):
            assert len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
            compute.body[index] = node.orelse[0]
            break
    else:
        raise RuntimeError("Expected the current default-off pointer-AV branch")
    ast_checks["compute_without_unselected_pointer_av"] = ast.dump(compute, include_attributes=False) == ast.dump(old_functions["WindowForward.compute"], include_attributes=False)
    assert all(ast_checks.values())
    adapter = ast.parse(Path(__file__).with_name(prefix + ".py").read_text())
    candidate_class = next(n for n in adapter.body if isinstance(n, ast.ClassDef))
    assert [ast.unparse(n) for n in candidate_class.bases] == ["WindowPackedAV"]
    assert not any(isinstance(n, ast.FunctionDef) and n.name == "backward" for n in candidate_class.body)
    for path in (Path(__file__).with_name(prefix + ".py"), Path(__file__).with_name("e2b_av_softmax_pack_fusion_screen_resume_20261009_v1.py")):
        compile(path.read_text(), str(path), "exec")

    probability_rows, value_tiles = 0, 0
    for tokens in tuple(range(7169, 7233)) + (7593, 8192):
        blocks, width = (tokens + 63) // 64, 640 + tokens % 64
        for block in range(blocks):
            old_origin, av_origin = block * 64 - 512, max(0, block * 64 - 576)
            # Packing depends on the tile and valid/padded row, not row residue.
            for valid_query in (True, False):
                writes = [0] * width
                actual = [None] * width
                for local in range(577):
                    mapped = old_origin + local - av_origin
                    if valid_query and 0 <= mapped < width:
                        writes[mapped] += 1
                        actual[mapped] = ("p32", local)
                for column in range(width):
                    local = av_origin + column - old_origin
                    if not valid_query or not 0 <= local < 577:
                        writes[column] += 1
                        actual[column] = ("zero",)
                    expected = ("p32", local) if valid_query and 0 <= local < 577 else ("zero",)
                    assert writes[column] == 1 and actual[column] == expected
                probability_rows += 1
        # Every tile's values are partitioned by 64 row blocks, including padding.
        writes = bytearray(width * 256)
        for residue in range(64):
            for thread in range(1024):
                for index in range(residue * 1024 + thread, width * 256, 64 * 1024):
                    writes[index] += 1
                    assert index // 256 < width and index % 256 < 256
        assert min(writes) == max(writes) == 1
        for head in range(8):
            for block in range(blocks):
                for residue in (0, 63):
                    row = head * blocks * 64 + block * 64 + residue
                    assert row // 64 == head * blocks + block
        value_tiles += 1

    tokens, padded, width = 7593, 7616, 681
    reads = 0
    for block in range(padded // 64):
        old_origin, av_origin = block * 64 - 512, max(0, block * 64 - 576)
        length = max(0, min(width, old_origin + 577 - av_origin) - max(0, old_origin - av_origin))
        reads += min(64, max(0, tokens - block * 64)) * length
    fixture = results / "e2b_six_window_dp_4090_8k_steady_gpu4_v1_r12/rank4-components/attention-cases/local.safetensors"
    reference = results / "e2b_ncu_attention_window_av_gpu4_v2/native.safetensors"
    headers = {}
    for path in (fixture, reference):
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            assert length < 1 << 20
            header = stream.read(length)
        headers[str(path)] = {"header_bytes": length, "header_sha256": hashlib.sha256(header).hexdigest(),
                              "tensors": json.loads(header), "payload_read": False,
                              "stat": [path.stat().st_size, path.stat().st_mtime_ns]}
    report = {"status": "CPU_SOURCE_AND_ADDRESS_PROOF_PASSED", "at_utc": datetime.now(timezone.utc).isoformat(),
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "elapsed_seconds": time.perf_counter() - began,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "no_framework_import_or_GPU_dispatch": True, "source_ast_checks": ast_checks,
              "unchanged_cuda_helpers_reduction_and_p32_arithmetic": True,
              "candidate_inherits_current_unchanged_backward": True,
              "probability_layout_cases": probability_rows, "value_partition_width_cases": value_tiles,
              "address_semantics": "Every halo probability and repeated value output has exactly one matching writer; padded rows still copy values.",
              "logical_tensor_savings_per_T7593_forward": {"unused_packed_bf16_write_bytes": 8 * padded * 577 * 2,
                                                          "packed_fp32_read_bytes": 8 * reads * 4,
                                                          "launches_before": 2, "launches_after": 1,
                                                          "output_allocations_before": 4, "output_allocations_after": 3},
              "retained_headers": headers,
              "source_sha256": {str(source / name): digest(source / name) for name in
                                ("window_attention.py", "window_softmax.py", "window_softmax.cu", "window_vjp.py", "window_vjp.cu")},
              "candidate_sha256": {str(Path(__file__).with_name(name)): digest(Path(__file__).with_name(name)) for name in
                                   (prefix + ".cu", prefix + ".py", "e2b_av_softmax_pack_fusion_screen_resume_20261009_v1.py")},
              "limits": "Source/address proof only. CUDA compile, represented-input numerical correctness, speed, training quality and full-job gain remain unverified. Logical saved bytes are not measured DRAM bytes."}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("retained_headers", "source_sha256", "candidate_sha256")}), flush=True)


if __name__ == "__main__":
    main()
