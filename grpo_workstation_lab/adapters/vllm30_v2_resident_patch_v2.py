"""Render V2 resident hooks from the exact previously staged capture sources."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


LAB_ADAPTERS = Path(__file__).resolve().parent
SOURCE = LAB_ADAPTERS / "vllm30_v2_capture_staged_v1"
PINS = {
    "vllm/v1/worker/gpu/model_runner.py":
        "8f5e60cdf1345932a8ec51f7288b6ae8a049f8e71fe9805375deedad8b1a950f",
    "vllm/v1/engine/output_processor.py":
        "da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81",
}
LOAD_ANCHOR = '''            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )
'''
LOAD_INSERT = '''            if __import__("os").environ.get("GRPO_LAB_V2_RESIDENT_DIR"):
                from vllm30_v2_resident_hook_v2 import after_model_load
                after_model_load(self)
'''
REQUEST_ANCHOR = '''            req_id = new_req_data.req_id
'''
REQUEST_INSERT = '''            if __import__("os").environ.get("GRPO_LAB_V2_RESIDENT_DIR"):
                from vllm30_v2_resident_hook_v2 import before_request
                before_request(self, new_req_data, req_id)
'''


def _once(source: str, anchor: str, insertion: str) -> str:
    if source.count(anchor) != 1:
        raise ValueError(f"resident hook anchor count differs: {source.count(anchor)}")
    return source.replace(anchor, anchor + insertion, 1)


def render() -> dict[str, str]:
    result = {}
    for relative, digest in PINS.items():
        raw = (SOURCE / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"V1 staged source SHA256 differs: {relative}")
        result[relative] = raw.decode()
    worker = "vllm/v1/worker/gpu/model_runner.py"
    result[worker] = _once(result[worker], LOAD_ANCHOR, LOAD_INSERT)
    result[worker] = _once(result[worker], REQUEST_ANCHOR, REQUEST_INSERT)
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
