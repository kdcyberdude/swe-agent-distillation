"""Source inversion, default-off and BF16 contract checks; no framework or GPU."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import resource
import struct
import subprocess
import sys
import time

HERE = Path(__file__).parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def bf16(value):
    bits = struct.unpack("I", struct.pack("f", value))[0]
    bits += 0x7fff + ((bits >> 16) & 1)
    return struct.unpack("f", struct.pack("I", bits & 0xffff0000))[0]


def main():
    os.sched_setaffinity(0, {43})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    start = time.monotonic()
    source_adapter = HERE / "baseline32k-mirage-native-ir-rmsnorm-v1.py"
    primitive = HERE / "baseline32k-mirage-rmsnorm-primitive-v1.cu"
    candidate_path = HERE / "baseline32k-mirage-rmsnorm-candidate-v1.py"
    probe = HERE / "baseline32k-mirage-rmsnorm-probe-v1.py"
    adapter = load(source_adapter, "_private_mpk_task")
    candidate = load(candidate_path, "_private_mpk_standalone")
    modified = adapter.source_changes()
    for rel, old, new in ((adapter.KERNEL, adapter.OLD_KERNEL, adapter.NEW_KERNEL),
                          (adapter.FRONTEND, adapter.OLD_FRONTEND, adapter.NEW_FRONTEND)):
        assert modified[rel].decode().replace(new, old).encode() == (adapter.UPSTREAM / rel).read_bytes()
    assert primitive.read_bytes() == adapter.standalone_cuda_source()
    for callback in (lambda: adapter.prepare_private_sources(HERE / "never-write-here"),
                     lambda: adapter.add_onepass_norm(None, None, None, None, None),
                     lambda: candidate.compile_candidate(HERE / "never-compile.so", arch="sm_120"),
                     lambda: candidate.bind(None, HERE / "never-compile.so")):
        try:
            callback()
        except RuntimeError:
            pass
        else:
            raise AssertionError("A default-off boundary permitted work")
    default = subprocess.run([sys.executable, str(probe)], capture_output=True, text=True, timeout=5)
    assert default.returncode == 0 and json.loads(default.stdout)["GPU_calls"] == 0
    assert not (HERE / "never-write-here").exists() and not (HERE / "never-compile.so").exists()

    selector = ast.parse((adapter.UPSTREAM / adapter.FRONTEND).read_text())
    cls = next(n for n in selector.body if isinstance(n, ast.ClassDef) and n.name == "PersistentKernel")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "rmsnorm_layer")
    original_selector = next(n for n in ast.walk(fn) if isinstance(n, ast.IfExp))
    private = ast.parse(modified[adapter.FRONTEND].decode())
    pcls = next(n for n in private.body if isinstance(n, ast.ClassDef) and n.name == "PersistentKernel")
    pfn = next(n for n in pcls.body if isinstance(n, ast.FunctionDef) and n.name == "rmsnorm_layer")
    private_selector = next(n for n in ast.walk(pfn) if isinstance(n, ast.IfExp))
    routes = []
    for cc in (80, 86, 89, 90, 100, 120):
        obj = type("Properties", (), {"target_cc": cc})()
        old = eval(compile(ast.Expression(original_selector), "original", "eval"), {"self": obj})
        new = eval(compile(ast.Expression(private_selector), "private", "eval"), {"self": obj})
        assert (old == new) == (cc != 120)
        assert (new == "rmsnorm") == (cc in (80, 86, 89, 120))
        routes.append({"cc": cc, "original": old, "private": new})

    rng = random.Random(20261012)
    witnesses = []
    for _ in range(4096):
        x = bf16(rng.uniform(-2, 2))
        w = bf16(rng.uniform(.5, 1.5))
        inv = f32(1 / math.sqrt(rng.uniform(.01, 2) + 1e-6))
        native_ir = bf16(f32(bf16(f32(x * inv)) * w))
        original_mpk = bf16(f32(x * f32(inv * w)))
        if native_ir != original_mpk and len(witnesses) < 8:
            witnesses.append({"represented_BF16_input": x, "represented_BF16_weight": w,
                              "FP32_inverse_rms": inv, "native_IR_two_rounds": native_ir,
                              "original_MPK_round_after_weight": original_mpk})
    assert witnesses
    widths = {width: width * 6 + 16 for width in (256, 512, 1536, 5376)}
    assert all(width % 128 == 0 and n < 48 * 1024 for width, n in widths.items())
    # MPK scheduler counts are dynamic, so 160 workers can cover170 SMs with40 schedulers.
    plans = [{"GPU": "RTX5090", "physical_SM_count": 170, "workers": 160, "local_schedulers": 40},
             {"GPU": "RTX4090", "physical_SM_count": 128, "workers": 120, "local_schedulers": 32}]
    for plan in plans:
        w, s = plan["workers"], plan["local_schedulers"]
        assert w <= 160 and s > 0 and s % 4 == 0 and w + s // 4 == plan["physical_SM_count"]
        plan.update(remote_schedulers=0, worker_pointer_array_entries=2 * w,
                    scheduler_pointer_array_entries=s + 1, workers_per_scheduler_macro=w // s + 1,
                    runtime_occupancy_qualified=False)
    assert not any(name.startswith(("torch", "triton", "mirage")) for name in sys.modules)
    print(json.dumps({"schema": "baseline32k_mirage_rmsnorm_CPUproof_v1", "status": "PASS",
                      "source_pins": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (source_adapter, primitive, candidate_path, probe, Path(__file__))},
                      "default_off_boundaries": 5, "exact_source_inversion": True,
                      "norm_routes": routes, "BF16_scalar_screen_count": 4096, "rounding_witnesses": witnesses,
                      "standalone_dynamic_shared_bytes": widths, "nominal_scheduler_plans": plans,
                      "GPU_calls": 0, "CUDA_compile": False, "framework_imports": False,
                      "wall_seconds": time.monotonic() - start, "cpu_affinity": [43],
                      "qualification": "Source/represented rounding only; actual GPU reduction, native accuracy, speed, MPK launch occupancy and actor integration remain unknown"}, indent=2))


if __name__ == "__main__":
    main()
