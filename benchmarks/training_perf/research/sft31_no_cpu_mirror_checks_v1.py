"""CPU-only draft/cache checks; fake CUDA never invokes a device or kernel."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py"
PATCH = Path(__file__).with_name("sft31-no-cpu-mirror-v1.patch")
BASE_SHA = "4e70883495c32790a758035be44cff823f366e6e5fa2f41498c6d57dab467022"
POST_SHA = "3418ef64d07a3d9194c5b0879698d55828faebe91f561f591a45ec7975c03e21"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def definitions(source):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(source).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def exercise(source, checkpoint, disable=False, forbid_cpu=False):
    calls, current_device = Counter(), [4]

    class Tensor:
        def __init__(self, data):
            self.data = data
            self.dtype, self.shape = data.dtype, tuple(data.shape)

        def t(self):
            return Tensor(self.data.t())

        def contiguous(self):
            return Tensor(self.data.contiguous())

        def to(self, device):
            calls["to_device"] += 1
            return Tensor(self.data.clone())

        def cpu(self):
            calls["cpu_mirror"] += 1
            assert not forbid_cpu, "Experimental path called a CPU mirror"
            return Tensor(self.data.clone())

        def numel(self):
            return self.data.numel()

        def element_size(self):
            return self.data.element_size()

    packs = torch.arange(2048 * 8, dtype=torch.int32).reshape(2048, 8)
    scales = (torch.arange(2048 * 2).reshape(2048, 2) / 64).to(torch.bfloat16)

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_tensor(self, key):
            return Tensor(packs if key.endswith("weight_packed") else scales)

    def repack(q, **kwargs):
        calls["repack"] += 1
        return Tensor(torch.flip(q.data, (0, 1)))

    def permute(s, **kwargs):
        calls["permute"] += 1
        return Tensor(torch.flip(s.data, (1,)).contiguous())

    fake_modules = {}
    for name in ("safetensors", "vllm", "vllm.model_executor", "vllm.model_executor.layers",
                 "vllm.model_executor.layers.quantization", "vllm.model_executor.layers.quantization.utils"):
        fake_modules[name] = ModuleType(name)
    fake_modules["safetensors"].safe_open = lambda *a, **k: Reader()
    fake_modules["vllm"]._custom_ops = SimpleNamespace(gptq_marlin_repack=repack)
    fake_modules["vllm.model_executor.layers.quantization.utils"].marlin_utils = SimpleNamespace(
        marlin_padded_nk=lambda n, k, group: (n, k), marlin_permute_scales=permute)
    saved_modules = {k: sys.modules.get(k) for k in fake_modules}
    sys.modules.update(fake_modules)
    try:
        module = ModuleType("prepared_cache_draft")
        module.__file__ = str(SOURCE)
        exec(compile(source, str(SOURCE), "exec"), module.__dict__)
        module.torch = SimpleNamespace(int32=torch.int32, bfloat16=torch.bfloat16,
            cat=lambda values, dim: Tensor(torch.cat([v.data for v in values], dim=dim)),
            cuda=SimpleNamespace(current_device=lambda: current_device[0]))
        if disable:
            module.disable_native_marlin_cpu_mirror()
        spec = {"path": str(checkpoint), "checkpoint_stat": module.checkpoint_stat(checkpoint),
                "group_stems": ("projection",), "group_shape": (2048, 64), "layer": 0}
        device = SimpleNamespace(type="cuda", index=4)
        first = module._native_prepared(spec, device)
        assert module._native_prepared(spec, device) is first
        assert calls["repack"] == 1 and calls["permute"] == 1
        # GPU-only eviction retains original source behavior, including CPU eviction.
        module.clear_native_marlin_gpu_cache()
        second = module._native_prepared(spec, device)
        assert calls["repack"] == 2
        assert all(torch.equal(a.data.view(torch.uint8), b.data.view(torch.uint8)) for a,b in zip(first, second))
        if disable:
            assert calls["cpu_mirror"] == 0 and not module._CPU_CACHE
            assert module._METRICS["CPU_prepared_bytes"] == module._METRICS["CPU_peak_prepared_bytes"] == 0
            current_device[0] = 5
            try:
                module._native_prepared(spec, SimpleNamespace(type="cuda", index=5))
                raise AssertionError("Mixed-device experimental process was accepted")
            except RuntimeError as error:
                assert "one CUDA device" in str(error)
            current_device[0] = 4
            try:
                module._native_prepared(spec, SimpleNamespace(type="cuda", index=5))
                raise AssertionError("Non-current device was accepted")
            except RuntimeError as error:
                assert "current rank CUDA device" in str(error)
            try:
                module.disable_native_marlin_cpu_mirror()
                raise AssertionError("Late reconfiguration was accepted")
            except RuntimeError as error:
                assert "before native use" in str(error)
            module._CPU_CACHE[("unexpected",)] = first
            try:
                module._native_prepared(spec, device)
                raise AssertionError("Unexpected CPU cache was accepted")
            except RuntimeError as error:
                assert "no prepared CPU cache" in str(error)
            module._CPU_CACHE.clear()  # Remove the deliberately injected invalid state.
        else:
            assert calls["cpu_mirror"] == 4 and module._METRICS["CPU_prepared_bytes"] > 0
            # Force only the GPU entry out to exercise the original CPU-cache-hit branch.
            module._GPU_CACHE[4]["items"].clear()
            module._GPU_CACHE[4]["bytes"] = 0
            cached = module._native_prepared(spec, device)
            assert calls["repack"] == 2 and calls["to_device"] == 6
            assert all(torch.equal(a.data.view(torch.uint8), b.data.view(torch.uint8)) for a,b in zip(first, cached))
            module.clear_native_marlin_caches()
            assert not module._CPU_CACHE and not module._GPU_CACHE
            assert all(v == 0 for v in module._METRICS.values())
        return {"calls": dict(calls), "prepared_values_sha256": [sha(t.data.contiguous().view(torch.uint8).numpy().tobytes()) for t in first],
                "cache_readout": module.cache_readout()}
    finally:
        for name, value in saved_modules.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not torch.cuda.is_initialized()
    original = SOURCE.read_bytes()
    assert sha(original) == BASE_SHA
    with tempfile.TemporaryDirectory() as work:
        candidate = Path(work) / "candidate.py"
        subprocess.run(["patch", "--batch", "--silent", "--output", str(candidate), str(SOURCE), str(PATCH)], check=True)
        modified = candidate.read_bytes()
        assert sha(modified) == POST_SHA
        old_defs, new_defs = definitions(original), definitions(modified)
        changed = sorted(k for k in old_defs if old_defs[k] != new_defs[k])
        assert changed == ["_native_prepared", "cache_readout"]
        assert new_defs["_native_forward"] == old_defs["_native_forward"]
        assert new_defs["NativeMarlinFixedBase"] == old_defs["NativeMarlinFixedBase"]
        checkpoint = Path(work) / "checkpoint"
        checkpoint.write_bytes(b"fixed CPU test identity")
        old = exercise(original, checkpoint)
        default = exercise(modified, checkpoint)
        optimized = exercise(modified, checkpoint, disable=True, forbid_cpu=True)
        assert old == {k: v for k,v in default.items() if k != "cache_readout"} | {"cache_readout": {k:v for k,v in default["cache_readout"].items() if k not in ("CPU_prepared_mirror_enabled", "no_CPU_mirror_device_index")}}
        assert optimized["prepared_values_sha256"] == default["prepared_values_sha256"]
    assert not torch.cuda.is_initialized()
    report = {"status": "PASS", "CUDA_initialized": False, "base_sha256": BASE_SHA, "post_sha256": POST_SHA,
        "patch_sha256": sha(PATCH.read_bytes()), "checks_sha256": sha(Path(__file__).read_bytes()),
        "existing_function_AST_changes": changed, "default": default, "no_cpu_mirror": optimized,
        "verified": ["Original default cache/mirror behavior and CPU-hit fallback unchanged",
            "Same fake-prepared q/scales bytes; zero experimental CPU mirror calls",
            "Same GPU-only eviction/cold-repack semantics; no cache growth",
            "One current CUDA device per experimental process; late/mixed cache mode rejected",
            "Native GPU forward dispatch and dense BF16 input VJP AST unchanged"],
        "limitations": ["CPU fake CUDA operations do not measure actual kernel correctness, memory peak, overlap or speed.",
            "No SFT wiring applied. GPU candidate validation remains unmeasured."]}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
