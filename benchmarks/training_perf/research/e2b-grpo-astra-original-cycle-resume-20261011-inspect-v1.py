# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Named-source inspection only; no imported providers or runtime actions."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREFIX = "e2b-grpo-astra-original-cycle-resume-20261011-"
LIMIT = 64 * 2**20
reads = []
used = 0


def read(path):
    global used
    path = Path(path)
    before = path.stat()
    if before.st_size > 8 * 2**20 or used + before.st_size > LIMIT:
        raise ValueError("Read cap: " + str(path))
    with path.open("rb") as stream:
        raw = stream.read(before.st_size + 1)
    after = path.stat()
    used += len(raw)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) or len(raw) != before.st_size:
        raise ValueError("Changed file: " + str(path))
    pin = dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    reads.append(pin)
    return raw


def main():
    packet = json.loads(read(HERE / "e2b-grpo-eight-request-resume-20261008-packet-v1.json"))
    source_results = []
    deferred = []
    for name, expected in packet["source_sha256"].items():
        path = Path(name)
        # Only actual Python source under the repository, excluding result artifacts.
        if path.suffix == ".py" and path.is_relative_to(ROOT / "benchmarks") and not path.is_relative_to(ROOT / "benchmarks/results"):
            try:
                raw = read(path)
                current = hashlib.sha256(raw).hexdigest()
                source_results.append(dict(path=name, expected=expected, current=current, matches=current == expected))
            except FileNotFoundError:
                source_results.append(dict(path=name, expected=expected, missing=True, matches=False))
        else:
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                size = None
            deferred.append(dict(path=name, expected=expected, bytes=size, disposition="stat_only_not_read"))
    for name in ("e2b-grpo-original-cycle-current-admission-prep-resume-20261011-preparation-v1.json", "e2b-grpo-original-cycle-current-admission-prep-resume-20261011-proof-v1.json"):
        path = HERE / name
        if path.exists():
            read(path)
    output = dict(schema="e2b_original_cycle_named_source_inspection_v1", source_results=source_results,
                  mismatches=[r for r in source_results if not r["matches"]], deferred=deferred,
                  reads=reads, total_bytes_read=used, read_limit_bytes=LIMIT,
                  framework_GPU_Docker_queue_lease_actions=0, runtime_ready=False)
    target = HERE / (PREFIX + "inspection-v1.json")
    with target.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(output=str(target), bytes_read=used, sources=len(source_results), mismatches=output["mismatches"], deferred=len(deferred))))


if __name__ == "__main__":
    main()
