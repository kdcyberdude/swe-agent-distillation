"""Retain a bounded, commit-pinned Mirage source subset; never import Mirage/CUDA."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
REVISION = "f9eb70c254acefc9f3667b2a973d0dcf25471fce"
TREE = "986e5a5867cb6f4687b98bf4cca6ba2691c5da0f"
DEST = ROOT / "benchmarks/results/training_perf/baseline32k-mirage-source-review-v1"
PATHS = (
    "README.md", "INSTALL.md", "setup.py", "config.cmake", "CMakeLists.txt",
    "python/mirage/mpk/persistent_kernel.py",
    "include/mirage/persistent_kernel/persistent_kernel.cuh",
    "include/mirage/persistent_kernel/runtime_header.h",
    "include/mirage/persistent_kernel/tasks/common/worker_config.h",
    "include/mirage/persistent_kernel/tasks/common/sampling.cuh",
    "include/mirage/persistent_kernel/tasks/ampere/norm_linear.cuh",
    "include/mirage/persistent_kernel/tasks/ampere/task_header.cuh",
    "include/mirage/persistent_kernel/tasks/ampere/allreduce.cuh",
    "include/mirage/persistent_kernel/tasks/ampere/multitoken_paged_attention_4_16.cuh",
    "include/mirage/persistent_kernel/tasks/blackwell/task_header.cuh",
    "include/mirage/persistent_kernel/tasks/blackwell/allreduce.cuh",
    "include/mirage/persistent_kernel/tasks/blackwell/linear_sm100_mpk.cuh",
    "include/mirage/persistent_kernel/tasks/blackwell/sampling_sm100.cuh",
    "include/mirage/persistent_kernel/tasks/blackwell/attention_sm100.cuh",
    "demo/qwen3/demo.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if not args.fetch:
        print(json.dumps({"default_off": True, "network_bytes": 0, "gpu_work": False}))
        return
    os.sched_setaffinity(0, {43})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    started = time.monotonic()
    budget = 50 << 20
    transferred = 0

    def get(url):
        nonlocal transferred
        if time.monotonic() - started > 180:
            raise TimeoutError("CPU source-fetch 180-second limit")
        with urllib.request.urlopen(url, timeout=20) as response:
            raw = response.read(min(budget - transferred + 1, 4 << 20))
        transferred += len(raw)
        if transferred > budget or len(raw) >= 4 << 20:
            raise ValueError("Source response exceeds the declared network budget")
        return raw

    def retain(rel, raw):
        dest = DEST / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.read_bytes() != raw:
                raise ValueError(f"Refuse to replace retained source: {rel}")
        else:
            with dest.open("xb") as stream:
                stream.write(raw)
        return {"path": str(dest.relative_to(ROOT)), "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()}

    commit_url = f"https://api.github.com/repos/mirage-project/mirage/commits/{REVISION}"
    commit_raw = get(commit_url)
    commit = json.loads(commit_raw)
    if commit["sha"] != REVISION or commit["commit"]["tree"]["sha"] != TREE:
        raise ValueError("Pinned commit/tree mismatch")
    tree_url = f"https://api.github.com/repos/mirage-project/mirage/git/trees/{TREE}?recursive=1"
    tree_raw = get(tree_url)
    tree = json.loads(tree_raw)
    if tree["sha"] != TREE or tree.get("truncated"):
        raise ValueError("Complete pinned tree unavailable")
    blobs = {row["path"]: row for row in tree["tree"] if row["type"] == "blob"}
    records = [retain("commit.json", commit_raw), retain("tree.json", tree_raw)]
    for rel in PATHS:
        item = blobs[rel]
        if item["size"] > 2 << 20:
            raise ValueError(f"Unexpectedly large selected file: {rel}")
        url = f"https://raw.githubusercontent.com/mirage-project/mirage/{REVISION}/{rel}"
        raw = get(url)
        git_sha = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if len(raw) != item["size"] or git_sha != item["sha"]:
            raise ValueError(f"Git blob mismatch: {rel}")
        row = retain(rel, raw)
        row.update(upstream_path=rel, source_url=url, git_blob_sha1=git_sha)
        records.append(row)
    print(json.dumps({"schema": "baseline32k_mirage_source_review_v1", "revision": REVISION,
                      "commit_date_utc": commit["commit"]["committer"]["date"],
                      "tree": TREE, "source_files": records,
                      "network_bytes": transferred, "retained_bytes": sum(x["bytes"] for x in records),
                      "cpu_affinity": sorted(os.sched_getaffinity(0)),
                      "wall_seconds": time.monotonic() - started,
                      "cuda_imports": False, "package_installation": False}, indent=2))


if __name__ == "__main__":
    main()
