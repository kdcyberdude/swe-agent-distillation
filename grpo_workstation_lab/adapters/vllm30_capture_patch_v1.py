"""Render exact-source-pinned, lab-owned copies of vLLM 0.30 tap files.

This never writes to the installed vLLM package. An orchestrator must review
and deploy the rendered files only into a fresh isolated service environment.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

PINS = {
    "vllm/v1/worker/gpu_model_runner.py": "87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51",
    "vllm/v1/engine/output_processor.py": "e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329",
}
WORKER_ANCHOR = "        if spec_decode_metadata is None:\n            return self.sampler(\n"
WORKER_INSERT = "        self._grpo_lab_capture_ordinary = spec_decode_metadata is None\n"
COMMIT_ANCHOR = "            req_state.output_token_ids.extend(sampled_ids)\n"
COMMIT_INSERT = '''            if __import__("os").environ.get("GRPO_LAB_CAPTURE_DIR"):
                from vllm30_capture_tap_v1 import worker_step
                worker_step(self, sampler_output, req_idx, sampled_ids,
                            len(req_state.output_token_ids) - 1)
'''
TERMINAL_ANCHOR = "            # Free completed requests.\n            if finish_reason is not None:\n"
TERMINAL_INSERT = '''                if __import__("os").environ.get("GRPO_LAB_CAPTURE_DIR"):
                    from vllm30_capture_tap_v1 import native_terminal
                    native_terminal(req_state, finish_reason, stop_reason)
'''


def _replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"source anchor count {source.count(anchor)}; expected one")
    return source.replace(anchor, replacement, 1)


def render(source_root):
    result = {}
    for relative, expected in PINS.items():
        source = (Path(source_root) / relative).read_bytes()
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"source SHA256 differs: {relative}")
        result[relative] = source.decode()
    worker = "vllm/v1/worker/gpu_model_runner.py"
    terminal = "vllm/v1/engine/output_processor.py"
    result[worker] = _replace_once(result[worker], WORKER_ANCHOR,
                                    WORKER_INSERT + WORKER_ANCHOR)
    result[worker] = _replace_once(result[worker], COMMIT_ANCHOR,
                                    COMMIT_ANCHOR + COMMIT_INSERT)
    result[terminal] = _replace_once(result[terminal], TERMINAL_ANCHOR,
                                      TERMINAL_ANCHOR + TERMINAL_INSERT)
    for relative, source in result.items():
        compile(source, relative, "exec")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    allowed = Path(__file__).resolve().parent
    if args.output_root.resolve().parent != allowed:
        raise ValueError("rendered output must be a new lab adapters subdirectory")
    if args.output_root.exists():
        raise ValueError("output root already exists")
    result = render(args.source_root)
    args.output_root.mkdir(mode=0o700)
    for relative, source in result.items():
        path = args.output_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        path.chmod(0o600)
    for relative in result:
        print(args.output_root / relative)


if __name__ == "__main__":
    main()
