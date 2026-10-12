"""Measure the existing qualified eight/async recipe with process-scoped SYS."""
import hashlib
from pathlib import Path
import sys

import run_current as benchmark

SCRIPTS = Path(__file__).resolve().parent
LAB = benchmark.ROOT / "grpo_workstation_lab"
original_command = benchmark.command


def command(identity, execute):
    argv = original_command(identity, execute)
    argv[1] = str(SCRIPTS / "eight_parent.py")
    packet = LAB / "reports/native_CURRENT_eight_async_v1_CPU_candidate.json"
    argv[argv.index("--parent-packet-sha") + 1] = hashlib.sha256(packet.read_bytes()).hexdigest()
    argv[argv.index("--runtime-manifest") + 1] = str(LAB / "reports/ROOT_native_CURRENT_eight_async_runtime_recipe_v1.json")
    return argv


original_write = benchmark.write


def write(path, value):
    if path.name == "inputs.json":
        files = [Path(benchmark.__file__), SCRIPTS / "boot_evidence.py",
                 SCRIPTS / "eight_parent.py", SCRIPTS / "eight_replay_worker.py"]
        value["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        value["benchmark_configuration"] = {
            "NCCL_P2P_LEVEL": "SYS", "attention_streams": 8,
            "allocator": "backend:cudaMallocAsync",
            "scope": "Qualified eight/async execution recipe; immutable numerical CORE and original gates retained",
            "configuration_source_sha256": {Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        }
    original_write(path, value)


if __name__ == "__main__":
    if sys.argv[1:2] == ["current"]:
        sys.argv.pop(1)
    benchmark.command = command
    benchmark.write = write
    raise SystemExit(benchmark.main())
