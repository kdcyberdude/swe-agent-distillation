"""Default-off private Mirage SM120 shared-memory fix; no native files are patched."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "benchmarks/results/training_perf/baseline32k-mirage-source-review-v1/include/mirage/persistent_kernel/runtime_header.h"
SOURCE_SHA = "068f22f86fb56fb8d7c5adfcb561c81ce5d70b8f04d5990188b746e7cd8cf7d7"
OLD = "#if MPK_TARGET_CC >= 90\n"
NEW = "#if MPK_TARGET_CC >= 90 && MPK_TARGET_CC != 120\n"


def patched_header(raw: bytes) -> bytes:
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("The retained Mirage header changed")
    source = raw.decode()
    if source.count(OLD) != 2 or NEW in source:
        raise ValueError("Expected the two original shared-memory budget branches")
    patched = source.replace(OLD, NEW)
    if patched.replace(NEW, OLD) != source:
        raise ValueError("Header change is not exactly reversible")
    return patched.encode()


def prepare(output: Path, *, enabled=False):
    if not enabled:
        raise RuntimeError("Explicit private-source preparation required")
    output = output.resolve()
    if output.exists() or output == SOURCE.resolve():
        raise ValueError("A fresh private header is required")
    raw = patched_header(SOURCE.read_bytes())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(raw)
    return {"schema": "baseline32k_mirage_sm120_header_preparation_v1",
            "original_source": str(SOURCE), "original_sha256": SOURCE_SHA,
            "private_header": str(output), "private_sha256": hashlib.sha256(raw).hexdigest(),
            "changed_conditions": 2, "gpu_execution": False,
            "scope": "SM120 block budget enablement only; no compiler, numeric or performance qualification"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.prepare:
        print(json.dumps({"default_off": True, "files_written": 0, "gpu_execution": False}))
        return
    if args.output is None:
        parser.error("--prepare requires a fresh --output")
    print(json.dumps(prepare(args.output, enabled=True), indent=2))


if __name__ == "__main__":
    main()
