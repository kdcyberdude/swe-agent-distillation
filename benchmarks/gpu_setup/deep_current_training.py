"""Profile two actual CURRENT rounds, retaining the whole original update gate."""
import hashlib
from pathlib import Path
import sys

import eight_training as existing

SCRIPTS = Path(__file__).resolve().parent


def command(identity, execute):
    argv = existing.command(identity, execute)
    argv[1] = str(SCRIPTS / "deep_current_parent.py")
    return argv


def write(path, value):
    if path.name == "inputs.json":
        files = [Path(existing.benchmark.__file__), SCRIPTS / "boot_evidence.py",
                 Path(existing.__file__), SCRIPTS / "eight_parent.py",
                 Path(__file__), SCRIPTS / "deep_current_parent.py",
                 SCRIPTS / "deep_current_worker.py", SCRIPTS / "deep_profile_runtime.py"]
        value["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        value["benchmark_configuration"] = {
            "NCCL_P2P_LEVEL": "SYS", "attention_streams": 8, "allocator": "backend:cudaMallocAsync",
            "scope": "Diagnostic profiling of the qualified eight/async execution; all original numerical gates retained",
            "deep_profile": {"rounds": [2, 3], "nsys": "2026.3.2", "pytorch_activities": ["CPU"],
                             "pytorch_scope": "One first native MLP forward in round2",
                             "cpu_perf_sampling": False, "speed_comparison_admissible": False},
        }
    existing.original_write(path, value)


if __name__ == "__main__":
    if sys.argv[1:2] == ["current"]:
        sys.argv.pop(1)
    existing.benchmark.command = command
    existing.benchmark.write = write
    raise SystemExit(existing.benchmark.main())
