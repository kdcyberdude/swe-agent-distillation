"""Execute only the frozen NATURAL15 admission bytes after source checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys


LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "experiments/VLLM30V2NATURAL15"
ADAPTERS = LAB / "adapters"
FROZEN_GATES_SHA256 = "a473d5a20eb7c8768c0e6c6272204101e34b6a766f97f3ea06b94d79e219a0ba"
FROZEN_LAUNCHER_SHA256 = "38ba5b49e614518091c940f63697de2f7779311eab3e95fedaafeace7bef311e"


def read_checked(path: Path, expected: str) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError(f"gate source is not a regular file: {path}")
        with os.fdopen(fd, "rb", closefd=False) as source:
            raw = source.read()
    finally:
        os.close(fd)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError(f"gate source SHA differs: {path}")
    return raw


def checked_admission_bytes(output: Path) -> tuple[Path, bytes]:
    if output != OUT / "actor_admission.json":
        raise RuntimeError("admission output path differs")
    gates = json.loads(read_checked(OUT / "live_gates_plan.json", FROZEN_GATES_SHA256))
    controls = json.loads((OUT / "external_controls_plan.json").read_text())
    if (gates.get("id") != "VLLM30V2NATURAL15" or
            controls.get("live_gates_sha256") != FROZEN_GATES_SHA256 or
            controls.get("admission_guard_source_sha256") != hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()):
        raise RuntimeError("NATURAL15 admission control binding differs")
    target = ADAPTERS / "vllm30_v2_natural15_actor_admission_v1.py"
    expected_command = [sys.executable, str(target), "--output", str(output)]
    if gates.get("actor_admission_target_command") != expected_command:
        raise RuntimeError("NATURAL15 admission target command differs")
    read_checked(ADAPTERS / "vllm30_v2_natural15_live_witness_v1.py",
                 gates["witness_source_sha256"])
    if controls.get("launcher_source_sha256") != FROZEN_LAUNCHER_SHA256:
        raise RuntimeError("NATURAL15 launcher control binding differs")
    read_checked(ADAPTERS / "vllm30_v2_natural15_resident_launcher_v1.py",
                 FROZEN_LAUNCHER_SHA256)
    return target, read_checked(target, gates["admission_source_sha256"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target, raw = checked_admission_bytes(args.output)
    sys.argv = [str(target), "--output", str(args.output)]
    sys.path.insert(0, str(ADAPTERS))
    exec(compile(raw, str(target), "exec"), {
        "__name__": "__main__", "__file__": str(target), "__package__": None,
    })


if __name__ == "__main__":
    main()
