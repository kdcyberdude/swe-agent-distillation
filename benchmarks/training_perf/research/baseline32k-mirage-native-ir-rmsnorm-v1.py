"""Default-off private MPK RMSNorm arithmetic/SM120 routing and onepass task builder."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "benchmarks/results/training_perf/baseline32k-mirage-source-review-v1"
KERNEL = "include/mirage/persistent_kernel/tasks/ampere/rmsnorm.cuh"
FRONTEND = "python/mirage/mpk/persistent_kernel.py"
PINS = {KERNEL: "9698b74dc93c9e46381303f534730d45045da983a1105e57c4e5b425b4916861", FRONTEND: "3f34a4deb9013c58a360409aa889435cec8fa31e219ad06fb76bc7ad93decd78"}
OLD_KERNEL = "    val *= rms_rcp * w;\n    shared_output_buffer[i] = (T)val;"
NEW_KERNEL = "    T normalized = (T)(val * rms_rcp);\n    shared_output_buffer[i] = (T)((float)normalized * w);"
OLD_FRONTEND = '"rmsnorm_hopper" if self.target_cc >= 90 else "rmsnorm"'
NEW_FRONTEND = '"rmsnorm_hopper" if self.target_cc >= 90 and self.target_cc != 120 else "rmsnorm"'
COPY = "include/mirage/persistent_kernel/tasks/common/copy_sm80.cuh"
UTILS = "include/mirage/persistent_kernel/tasks/common/utils.cuh"
PRIMITIVE_PINS = {COPY: "d57adf3c0c4fdd23a60711efb3b04c532f92dc5d925302270800f7283ed17f7c", UTILS: "d25d61fa9c388fff32f974804e41c3810eaf9b2a965630861e1ddf6dede856aa"}


def source_changes():
    changed = {}
    for rel, old, new in ((KERNEL, OLD_KERNEL, NEW_KERNEL), (FRONTEND, OLD_FRONTEND, NEW_FRONTEND)):
        raw = (UPSTREAM / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != PINS[rel]:
            raise ValueError("Changed pinned Mirage task source")
        text = raw.decode()
        if text.count(old) != 1 or new in text:
            raise ValueError("Unexpected task arithmetic or architecture selector")
        candidate = text.replace(old, new)
        if candidate.replace(new, old) != text:
            raise ValueError("Task source change is not exactly reversible")
        changed[rel] = candidate.encode()
    return changed


def prepare_private_sources(destination: Path, *, enabled=False):
    if not enabled:
        raise RuntimeError("Explicit private-source preparation required")
    destination = destination.resolve()
    if destination == UPSTREAM.resolve():
        raise ValueError("Original upstream files must remain immutable")
    changed = source_changes()
    targets = [destination / rel for rel in changed]
    if any(path.exists() for path in targets):
        raise ValueError("Fresh private task sources are required")
    records = {}
    for rel, raw in changed.items():
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
        records[rel] = hashlib.sha256(raw).hexdigest()
    return records


def add_onepass_norm(mpk, torch, x, weight, output, *, enabled=False):
    """Add only one normalized-vector task per row; never compile, sample or run."""
    if not enabled:
        raise RuntimeError("Explicit root task admission required")
    if mpk.mode != "onepass" or mpk.world_size != 1 or mpk.target_cc not in (89, 120):
        raise ValueError("Single-GPU SM89/SM120 onepass operation only")
    if x.ndim != 2 or x.shape[0] not in (1, 2) or x.shape[1] not in (256, 512, 1536, 5376):
        raise ValueError("Exact M1/M2 native norm vector geometry")
    if weight.shape != (x.shape[1],) or output.shape != x.shape:
        raise ValueError("Matching learned weight and output shape required")
    operands = (x, weight, output)
    if any(a.dtype != torch.bfloat16 or a.device.type != "cuda" or a.device != x.device
           or not a.is_contiguous() for a in operands):
        raise ValueError("Resident same-device contiguous BF16 operands required")
    spans = sorted((a.data_ptr(), a.data_ptr() + a.numel() * a.element_size()) for a in operands)
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Disjoint resident operands required")
    attached = [mpk.attach_input(torch_tensor=a, name=name)
                for a, name in zip(operands, ("native_ir_norm_input", "native_ir_norm_weight", "native_ir_norm_output"))]
    mpk.rmsnorm_layer(input=attached[0], weight=attached[1], output=attached[2],
                      grid_dim=(x.shape[0], 1, 1), block_dim=(128, 1, 1))
    return {"rows": x.shape[0], "vector_width": x.shape[1], "eps": 1e-6,
            "scope": "Task graph only; actual private package/header identity must be root-verified before compile",
            "weights_and_sampler_changed": False, "KV_access": False}


def standalone_cuda_source():
    """Reuse the exact MPK task body with installed CUDA BF16 and no MPK runtime."""
    originals = {}
    for rel, sha in PRIMITIVE_PINS.items():
        raw = (UPSTREAM / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Changed pinned Mirage copy/reduction helper")
        originals[rel] = raw.decode()
    util = originals[UTILS]
    a = util.index("__forceinline__ __device__ float shfl_xor_sync")
    b = util.index("/*!", a)
    shuffle = util[a:b].strip()
    body = source_changes()[KERNEL].decode()
    include = '#include "tasks/common/common_header.cuh"\n'
    if body.count(include) != 1:
        raise ValueError("Unexpected task include closure")
    body = body.replace(include, "")
    preamble = """// Mirage MPK task adaptation; original Apache-2.0 notices follow.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
constexpr int NUM_THREADS = 128;
constexpr int NUM_THREADS_PER_WARP = 32;
constexpr int NUM_WARPS = 4;
"""
    wrapper = """
template<int H>
__global__ void standalone_mirage_norm(__nv_bfloat16 const* x,
                                      __nv_bfloat16 const* w,
                                      __nv_bfloat16* y) {
  kernel::rms_norm_impl<__nv_bfloat16, 1, H>(x + blockIdx.x * H, w,
                                           y + blockIdx.x * H, 1e-6f);
}
extern "C" int launch_mirage_native_ir_norm(void const* x, void const* w,
                                           void* y, int rows, int width,
                                           cudaStream_t stream) {
  if (rows < 1 || rows > 64 || !x || !w || !y) return (int)cudaErrorInvalidValue;
  auto input = static_cast<__nv_bfloat16 const*>(x);
  auto weight = static_cast<__nv_bfloat16 const*>(w);
  auto output = static_cast<__nv_bfloat16*>(y);
  size_t shared = width * 3 * sizeof(__nv_bfloat16) + NUM_WARPS * sizeof(float);
  switch(width) {
    case 256: standalone_mirage_norm<256><<<rows, 128, shared, stream>>>(input, weight, output); break;
    case 512: standalone_mirage_norm<512><<<rows, 128, shared, stream>>>(input, weight, output); break;
    case 1536: standalone_mirage_norm<1536><<<rows, 128, shared, stream>>>(input, weight, output); break;
    case 5376: standalone_mirage_norm<5376><<<rows, 128, shared, stream>>>(input, weight, output); break;
    default: return (int)cudaErrorInvalidValue;
  }
  return (int)cudaGetLastError();
}
"""
    return (preamble + originals[COPY] + "\nnamespace kernel {\n" + shuffle
            + "\n}\n" + body + wrapper).encode()
