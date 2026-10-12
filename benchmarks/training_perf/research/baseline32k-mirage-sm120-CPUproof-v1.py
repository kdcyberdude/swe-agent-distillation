"""CPU compiler evaluates Mirage memory-budget branches without CUDA headers."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent


def main():
    os.sched_setaffinity(0, {43})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    start = time.monotonic()
    adapter = HERE / "baseline32k-mirage-sm120-header-v1.py"
    spec = importlib.util.spec_from_file_location("_private_mirage_header", adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = module.SOURCE.read_bytes()
    patched = module.patched_header(raw)
    assert patched.decode().replace(module.NEW, module.OLD).encode() == raw
    for mutation in (raw + b"\n", raw.replace(b"220 *", b"221 *", 1)):
        try:
            module.patched_header(mutation)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed upstream source was accepted")
    try:
        module.prepare(HERE / "should-never-be-created.h")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Preparation was enabled by default")
    assert not (HERE / "should-never-be-created.h").exists()

    # Use the real C++ preprocessor and constexpr evaluator on the source fragment.
    def fragment(source):
        text = source.decode()
        a = text.index("#if defined(MIRAGE_GRACE_HOPPER)")
        b = text.index("typedef unsigned long long int TaskId;", a)
        return text[a:b]

    compiler = "/usr/bin/c++"
    rows = []
    modes = ("ONEPASS", "OFFLINE", "ONLINE_NOTOKEN", "MULTI_TURN")
    for cc in (80, 86, 89, 90, 100, 120):
        for mode in modes:
            # SM120 uses the generic task family, so Grace-specific defines stay absent.
            defines = [f"-DMPK_TARGET_CC={cc}", f"-DMODE_{mode}"]
            if cc == 90:
                defines.append("-DMIRAGE_GRACE_HOPPER")
            elif cc == 100:
                defines.append("-DMIRAGE_GRACE_BLACKWELL")
            high_mode = mode in ("ONLINE_NOTOKEN", "MULTI_TURN")
            expected_total = ((220 if high_mode else 207) if cc in (90, 100)
                              else 99 if cc >= 86 else 160 if high_mode else 163) * 1024
            static = (6 if cc in (90, 100) else 3) * 1024
            proof = (fragment(patched)
                     + f"static_assert(MAX_DYNAMIC_SHARED_MEMORY_SIZE == {expected_total - static});\n"
                     + f"static_assert(WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE == {static});\n")
            if cc in (89, 120):
                proof += "static_assert(MAX_DYNAMIC_SHARED_MEMORY_SIZE + WORKER_RESERVED_STATIC_SHARED_MEMORY_SIZE <= 99 * 1024);\n"
            result = subprocess.run([compiler, "-std=c++17", "-x", "c++", "-fsyntax-only", *defines, "-"],
                                    input=proof, text=True, capture_output=True, timeout=5)
            assert result.returncode == 0, result.stderr
            old_check = subprocess.run([compiler, "-std=c++17", "-x", "c++", "-fsyntax-only", *defines, "-"],
                                       input=proof.replace(fragment(patched), fragment(raw), 1),
                                       text=True, capture_output=True, timeout=5)
            assert (old_check.returncode == 0) == (cc != 120), old_check.stderr
            rows.append({"compute_capability": cc, "mode": mode, "patched_dynamic_bytes": expected_total - static,
                         "reserved_static_bytes": static, "original_matches_patched": cc != 120,
                         "CPU_compiler_pass": True})
    assert not any(name.startswith(("torch", "triton", "mirage")) for name in sys.modules)
    print(json.dumps({"schema": "baseline32k_mirage_sm120_CPUproof_v1", "status": "PASS",
                      "private_header_sha256": hashlib.sha256(patched).hexdigest(),
                      "original_header_sha256": hashlib.sha256(raw).hexdigest(),
                      "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
                      "macro_cases": rows, "unchanged_other_architectures": True,
                      "reversible": True, "altered_upstream_rejected": 2, "default_off": True,
                      "cuda_execution": False, "framework_imports": False,
                      "compiler": compiler, "wall_seconds": time.monotonic() - start,
                      "peak_RSS_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      "cpu_affinity": sorted(os.sched_getaffinity(0)),
                      "limits": {"AS_bytes": 2 << 30, "per_compiler_seconds": 5},
                      "qualification": "CPU branch enablement only; actual CUDA compile, static storage, launch, numerics and speed remain unknown"}, indent=2))


if __name__ == "__main__":
    main()
