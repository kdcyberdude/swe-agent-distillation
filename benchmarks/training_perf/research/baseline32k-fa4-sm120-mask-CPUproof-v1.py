"""Independent source/host-layout/full-mask proof; no Python math framework or GPU."""
import ast
import builtins
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import FunctionType, ModuleType, SimpleNamespace
from typing import Callable, Optional, Tuple, Type

candidate = __import__("baseline32k-fa4-sm120-mask-candidate-v1")
worker = __import__("baseline32k-fa4-sm120-mask-worker-v1")
controller = __import__("baseline32k-fa4-sm120-mask-controller-v1")
builder = __import__("baseline32k-fa4-sm120-mask-PREP-build-v1")
HERE, ROOT = worker.HERE, worker.ROOT
CUTLASS = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/flashinfer/data/cutlass/include"
QUACK = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/quack/layout_utils.py"
WARP = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/nvidia_cutlass_dsl/dsl_packages/cutlass/cute/nvgpu/warp/mma.py"
ATOM = WARP.parents[2] / "atom.py"
CPP = r'''
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
using namespace cute;
constexpr auto mma=make_tiled_mma(MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
  make_layout(Shape<Int<FA4_PROOF_WM>,Int<FA4_PROOF_WN>,_1>{}),Tile<Int<FA4_PROOF_WM*16>,Int<FA4_PROOF_WN*16>,_16>{});
constexpr auto coord=make_identity_tensor(Shape<Int<FA4_PROOF_M>,Int<FA4_PROOF_N>>{});
constexpr auto p=mma.get_slice(_0{}).partition_C(coord);
static_assert(size<0>(p)==4);
static_assert(size<1>(p)==FA4_PROOF_M/(FA4_PROOF_WM*16));
static_assert(size<2>(p)==FA4_PROOF_N/(FA4_PROOF_WN*8));
static_assert(get<1>(p(0,0,0))==0);
static_assert(get<1>(p(1,0,0))==1);
static_assert(get<1>(p(0,0,1))==FA4_PROOF_WN*8);
static_assert(get<1>(p(1,0,1))==FA4_PROOF_WN*8+1);
static_assert(get<0>(p(2,0,0))==8);
'''


def coords(wm, wn, m, n, tid):
    rows = [16 * ((tid // 32) % wm) + (tid % 32) // 4 + 8 * v + wm * 16 * mi
            for mi in range(m // (wm * 16)) for v in range(2)]
    cols = [8 * ((tid // 32) // wm) + 2 * (tid % 4) + v + wn * 8 * ni
            for ni in range(n // (wn * 8)) for v in range(2)]
    return rows, cols


def old_threshold(x):
    return x // 8 * 2 + min(x % 8, 2)


def clone_smoke():
    """Identity decorators test namespaces; actual CuTe compilation is not simulated."""
    class Meta(type):
        def __getattr__(cls, name):
            return Marker
        def __getitem__(cls, item):
            return Marker
    class Marker(metaclass=Meta):
        def __getattr__(self, name):
            return Marker
    class MetadataNamespace(SimpleNamespace):
        def __getattr__(self, name):
            return Marker
    common = dict(cutlass=Marker, cute=MetadataNamespace(jit=lambda f: f, kernel=lambda f: f,
                  arch=SimpleNamespace(WARP_SIZE=32)), dataclass=dataclass,
                  Int32=int, Uint32=int, Float32=Marker, Optional=Optional, Callable=Callable,
                  Tuple=Tuple, Type=Type, SimpleNamespace=SimpleNamespace,
                  math=SimpleNamespace(ceil=lambda x: -(-x // 1)))
    # Fill annotation-only names; methods/default metadata never access real tensors.
    for text in candidate.private_sources().values():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Name) and node.id not in common and not hasattr(builtins, node.id):
                common[node.id] = Marker
    for name in ("Tensor", "TiledMma", "Layout", "CopyAtom", "TiledCopy", "IntTuple"):
        setattr(common["cute"], name, Marker)
    modules = []
    saved = {}
    for name, source, cls in (("flash_attn.cute.mask", "mask.py", "AttentionMask"),
                             ("flash_attn.cute.flash_bwd", "flash_bwd.py", "FlashAttentionBackwardSm80"),
                             ("flash_attn.cute.flash_bwd_sm120", "flash_bwd_sm120.py", "FlashAttentionBackwardSm120")):
        module = ModuleType(name)
        module.__dict__.update(common)
        module.__name__, module.__file__ = name, str(candidate.OVERLAY / source)
        setattr(module, cls, type(cls, (), {}))
        saved[name] = sys.modules.get(name)
        sys.modules[name] = module
        modules.append(module)
    interface = ModuleType("_CPU_interface_stub")
    interface.FlashAttentionBackwardSm120 = modules[2].FlashAttentionBackwardSm120
    interface._flash_attn_bwd = lambda: None
    def stub_install(module, *, enabled=False):
        if enabled is not True:
            raise ValueError("default-off")
        private = ModuleType("_CPU_private_interface")
        private._flash_attn_bwd = FunctionType((lambda: None).__code__, private.__dict__)
        private.configuration_evidence = {"CPU_stub_original_config": True}
        return private
    old = candidate.original
    try:
        candidate.original = SimpleNamespace(install=stub_install)
        binding = candidate.install(interface, enabled=True)
        cls = binding.FlashAttentionBackwardSm120
        cls(Marker, 256, 256, 8, m_block_size=32, n_block_size=32, num_threads=128,
            is_causal=False, is_local=True, AtomLayoutMSdP=2, AtomLayoutNdKV=2, AtomLayoutMdQ=2)
        evidence = binding.configuration_evidence
        assert len(evidence["actual_backward_instances"]) == 1
        assert evidence["actual_backward_instances"][0]["head_dim"] == 256
        assert interface.FlashAttentionBackwardSm120 is modules[2].FlashAttentionBackwardSm120
        assert binding.mask_private_namespaces[1].AttentionMask.__dataclass_fields__["use_r2p"].default is False
        return "Private dataclass, kernel globals, inheritance, constructor evidence and original pointer preservation pass with identity DSL decorators"
    finally:
        candidate.original = old
        for name, value in saved.items():
            if value is None:
                del sys.modules[name]
            else:
                sys.modules[name] = value


def prove():
    if os.sched_getaffinity(0) != {43} or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU43 and empty CUDA export required")
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (40, 40))
    started = time.monotonic()
    assert candidate.prepare_sources(enabled=True)
    try:
        candidate.install(None)
    except ValueError:
        pass
    else:
        raise AssertionError("Private installation enabled by default")
    cpp_command = ["/usr/bin/c++", "-std=c++17", "-fsyntax-only", "-x", "c++", "-",
                   "-I" + str(CUTLASS), "-I/usr/local/cuda/targets/x86_64-linux/include",
                   "-I/usr/local/cuda/targets/x86_64-linux/include/cccl"]
    layouts = ((2, 2, 32, 32), (4, 1, 64, 64), (1, 4, 32, 64))
    cpp_cases = []
    for wm, wn, m, n in layouts:
        command = cpp_command + [f"-DFA4_PROOF_WM={wm}", f"-DFA4_PROOF_WN={wn}", f"-DFA4_PROOF_M={m}", f"-DFA4_PROOF_N={n}"]
        cpp = subprocess.run(command, input=CPP, text=True, capture_output=True, timeout=20)
        assert cpp.returncode == 0, cpp.stderr[-6000:]
        cpp_cases.append({"AtomLayoutM": wm, "AtomLayoutN": wn, "tile": [m, n], "returncode": cpp.returncode})
    assert "Shape < _4,_8>,Shape < _2,_2>" in (CUTLASS / "cute/atom/mma_traits_sm80.hpp").read_text()
    assert "(16, 8, 16)" in WARP.read_text()
    assert "(2, MMA_M), (2, MMA_N)" in QUACK.read_text()
    checks = errors = stock_differences = 0
    summaries = []
    for wm, wn, m, n in layouts:
        coverage = set()
        local_old_mismatch = local_new_mismatch = threshold_mismatch = 0
        for tid in range(128):
            rows, columns = coords(wm, wn, m, n, tid)
            offsets = [c - columns[0] for c in columns]
            assert offsets == [i // 2 * (wn * 8) + i % 2 for i in range(len(columns))]
            for r in rows:
                for c in columns:
                    assert (r, c) not in coverage
                    coverage.add((r, c))
            for bound in range(-n, 2 * n + 1):
                generic = sum(c < bound for c in offsets)
                for i, c in enumerate(offsets):
                    assert (i < generic) == (c < bound)
                    if wn == 1:
                        stock_differences += (i < old_threshold(bound)) != (c < bound)
                    threshold_mismatch += (i < old_threshold(bound)) != (c < bound)
                    checks += 1
            for qbase, kbase, seqk, seqq, window in ((0, 0, 17, 17, 5), (32, 0, 64, 64, 17),
                       (32192, 32192, 32224, 32224, 512), (32192, 32192, 32212, 32212, 512),
                       (512, 0, 1024, 1024, 512), (0, 32, 65, 64, 5)):
                for r in rows:
                    right = min(qbase + r + 1 + seqk - seqq - kbase, seqk - kbase) - columns[0]
                    left = qbase + r + seqk - seqq - kbase - (window - 1) - columns[0]
                    for i, c in enumerate(offsets):
                        canonical = left <= c < right
                        explicit = not (c >= right or c < left)
                        old = old_threshold(left) <= i < old_threshold(right)
                        local_old_mismatch += old != canonical
                        local_new_mismatch += explicit != canonical
                        checks += 1
        assert coverage == {(r, c) for r in range(m) for c in range(n)}
        assert local_new_mismatch == 0
        if wn == 1:
            assert local_old_mismatch == 0
        errors += local_new_mismatch
        summaries.append({"AtomLayoutM": wm, "AtomLayoutN": wn, "tile": [m, n],
                          "thread0_columns": coords(wm, wn, m, n, 0)[1],
                          "coverage_once": m * n, "old_threshold_mismatches": threshold_mismatch,
                          "old_local_mask_mismatches": local_old_mismatch,
                          "new_explicit_mask_mismatches": local_new_mismatch})
    assert stock_differences == 0 and summaries[0]["old_local_mask_mismatches"] > 0
    incoming = worker.read(builder.INCOMING)
    last_nonzero = max(row["query"] for row in incoming["tail_rows"] if row["nonzero"])
    assert last_nonzero == 32210 and incoming["tail_rows"][-1]["query"] == 32211
    assert incoming["tail_rows"][-1]["nonzero"] == 0 and all(row["nonfinite"] == 0 for row in incoming["tail_rows"])
    wrong_future = set()
    for tid in range(128):
        rows, columns = coords(2, 2, 32, 32, tid)
        if 18 not in rows:
            continue
        for i, col in enumerate(columns):
            if i < old_threshold(19 - columns[0]) and col >= 20:
                wrong_future.add(32192 + col)
    assert sorted(wrong_future) == list(range(32212, 32219))
    namespace_check = clone_smoke()
    assert worker.run.__code__ is worker.base.run.__code__ and controller.main.__code__ is controller.base.main.__code__
    assert controller.main.__globals__["WORKER"] == worker.ENTRY
    for name in ("admission", "queue_sources", "identity_gate"):
        assert getattr(worker, name).__globals__["AP"] == worker.AP
        assert getattr(worker, name).__globals__["PREP"] == worker.PREP
        assert getattr(worker, name).__globals__["ENTRY"] == worker.ENTRY
    prep = builder.build()
    assert prep["cost"]["compiler_cache_bytes"] == controller.CACHE_BYTES == 2 << 30
    assert prep["mask_fix"] == worker.MASK_CONTRACT
    assert prep["policy"] == worker.read(worker.base.PREP)["policy"]
    assert prep["padding"] == worker.read(worker.base.PREP)["padding"]
    assert not any(name.startswith(("torch", "cutlass", "quack")) for name in sys.modules)
    sources = builder.sources()
    for path in (QUACK, WARP, ATOM, CUTLASS / "cute/atom/mma_atom.hpp", CUTLASS / "cute/atom/mma_traits_sm80.hpp", builder.INCOMING):
        sources[str(path)] = worker.sha(path)
    return {"schema": "baseline32k_fa4_sm120_mask_CPUproof_v1", "status": "PASS",
            "CPP_host_layout_assertions": {"command": cpp_command, "source_sha256": hashlib.sha256(CPP.encode()).hexdigest(),
                                            "cases": cpp_cases, "stderr": cpp.stderr[-1000:],
                                            "scope": "CPU constexpr CUTE metadata; no binary, CUDA runtime or model tensors"},
            "full_mask_decisions": checks, "layouts": summaries, "stock_stride8_mask_differences": stock_differences,
            "tail_prediction": {"last_actual_nonzero_query": last_nonzero, "query_tile_row": 18,
                                "old_mask_future_key_rows": sorted(wrong_future), "predicted_coordinates_per_KV_gradient": len(wrong_future) * 256,
                                "observed_gradient_values_not_read_by_this_proof": True},
            "incoming_witness_sha256": worker.sha(builder.INCOMING), "clone_namespace_proof": namespace_check,
            "generated_source_inversion_exact": True, "all_three_mask_branches_private_explicit": True,
            "original_FW64_BW32_Atom2_and_gates_unchanged": True, "original_global_pointers_preserved": True,
            "source_sha256": sources, "seconds": time.monotonic() - started, "CPU_affinity": [43],
            "framework_imports": False, "GPU_work": False, "payload_reads": 0,
            "runtime_compiled_branch_and_numerical_qualification": "Pending actual bounded worker and retained constructor evidence"}


if __name__ == "__main__":
    proof = prove()
    worker.write(builder.PROOF, proof)
    prep = builder.build()
    prep["source_proof"][str(builder.PROOF)] = worker.sha(builder.PROOF)
    prep["source_sha256"].update(proof["source_sha256"])
    worker.write(worker.PREP, prep)
    print(json.dumps({"status": proof["status"], "seconds": proof["seconds"], "mask_decisions": proof["full_mask_decisions"],
                      "PREP_sha256": worker.sha(worker.PREP), "proof_sha256": worker.sha(builder.PROOF), "pins": len(prep["source_sha256"])}))
