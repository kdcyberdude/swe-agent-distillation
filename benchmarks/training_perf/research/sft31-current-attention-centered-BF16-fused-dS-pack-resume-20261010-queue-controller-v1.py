"""Set the owned JIT cache before the admitted operation imports frameworks."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    item = plan["worker_source"]
    source = Path(item["path"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Pinned actual operation worker")
    if any(name in sys.modules for name in ("torch", "triton")):
        raise ValueError("Declare JIT cache before framework imports")
    cache = plan["Triton_JIT_contract"]["cache_directory"]
    if Path(cache) != output / "triton-cache" or "TRITON_CACHE_DIR" in os.environ:
        raise ValueError("Fresh output-owned JIT cache")
    os.environ["TRITON_CACHE_DIR"] = cache
    spec = importlib.util.spec_from_file_location("owned_fused_operation", source)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.run(plan_path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.run:
        if not args.plan or not args.output:
            raise ValueError("Explicit admitted operation arguments")
        run(args.plan, args.output)
    else:
        print('{"default_off":true,"GPU_calls":0}')
