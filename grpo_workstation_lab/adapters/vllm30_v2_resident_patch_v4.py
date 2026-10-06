"""Render V2 resident hooks from the exact previously staged capture sources."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


LAB_ADAPTERS = Path(__file__).resolve().parent
SOURCE = LAB_ADAPTERS / "vllm30_v2_capture_staged_v3"
PINS = {
    "vllm/v1/worker/gpu/model_runner.py":
        "48fd38cd2b1328bd1fd196f1db4c36bd8434886e768d6428e755f1086bc2196c",
    "vllm/v1/engine/output_processor.py":
        "da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81",
}
HOOK_OLD = "vllm30_v2_resident_hook_v3"
HOOK_NEW = "vllm30_v2_resident_hook_v4"


def render() -> dict[str, str]:
    result = {}
    for relative, digest in PINS.items():
        raw = (SOURCE / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"V2 staged source SHA256 differs: {relative}")
        result[relative] = raw.decode()
    worker = "vllm/v1/worker/gpu/model_runner.py"
    if result[worker].count(HOOK_OLD) != 2:
        raise ValueError("V2 resident hook count differs")
    result[worker] = result[worker].replace(HOOK_OLD, HOOK_NEW)
    before = """        finished_req_ids = scheduler_output.finished_req_ids
        if self.pooling_runner is not None:
"""
    after = """        finished_req_ids = scheduler_output.finished_req_ids
        if __import__("os").environ.get("GRPO_LAB_V2_RESIDENT_DIR"):
            from vllm30_v2_resident_hook_v4 import after_request_finished
            for finished_req_id in sorted(finished_req_ids):
                after_request_finished(self, finished_req_id)
        if self.pooling_runner is not None:
"""
    if result[worker].count(before) != 1:
        raise ValueError("V3 native finish insertion point differs")
    result[worker] = result[worker].replace(before, after)

    for relative, source in result.items():
        compile(source, relative, "exec")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.parent != LAB_ADAPTERS or output.exists():
        raise ValueError("output must be one new lab adapters subdirectory")
    rendered = render()
    output.mkdir(mode=0o700)
    for relative, source in rendered.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        path.chmod(0o600)
        print(path)


if __name__ == "__main__":
    main()
