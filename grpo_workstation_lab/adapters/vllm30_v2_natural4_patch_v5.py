"""Render isolated V5 modules from the frozen NATURAL3 V4 stage."""
from __future__ import annotations

import hashlib
from pathlib import Path


ADAPTERS = Path(__file__).resolve().parent
SOURCE = ADAPTERS / "vllm30_v2_capture_staged_v4"
DESTINATION = ADAPTERS / "vllm30_v2_capture_staged_v5"
SOURCE_PINS = {
    "vllm/v1/worker/gpu/model_runner.py":
        "65e3bc2f980bcd0a57de83d416c45ad4a79eb832980c7d09553d3044721d48f1",
    "vllm/v1/engine/output_processor.py":
        "da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81",
}


def render() -> dict[str, bytes]:
    rendered = {}
    for relative, digest in SOURCE_PINS.items():
        raw = (SOURCE / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"frozen V4 stage differs: {relative}")
        source = raw.decode()
        replacements = (
            ("vllm30_v2_resident_hook_v4", "vllm30_v2_resident_hook_v5", 3),
            ("vllm30_v2_capture_tap_v1", "vllm30_v2_capture_tap_v2", 2),
        ) if relative.endswith("model_runner.py") else (
            ("vllm30_v2_capture_tap_v1", "vllm30_v2_capture_tap_v2", 1),
        )
        for old, new, count in replacements:
            if source.count(old) != count:
                raise ValueError(f"V4 insertion count differs: {old}: {relative}")
            source = source.replace(old, new)
        if relative.endswith("model_runner.py"):
            old = 'and getattr(self, "_grpo_v2_requests", None)):'
            new = ('and (getattr(self, "_grpo_v2_requests", None) or '
                   'getattr(self, "_grpo_v2_warmup_ids", None))):')
            if source.count(old) != 1:
                raise ValueError("V4 postprocess guard differs")
            source = source.replace(old, new)
        compile(source, relative, "exec")
        rendered[relative] = source.encode()
    return rendered


def main() -> None:
    if DESTINATION.exists():
        raise ValueError("V5 staged destination already exists")
    rows = render()
    DESTINATION.mkdir(mode=0o700)
    for relative, raw in rows.items():
        path = DESTINATION / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        path.chmod(0o600)
        print(path, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
