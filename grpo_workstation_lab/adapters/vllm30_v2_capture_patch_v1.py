"""Render pinned V2 worker and shared terminal hook into a new lab directory.

Rendered copies are inert until a separately reviewed isolated import overlay
proves that every live worker and API process imports these exact bytes.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

PINS = {
    "vllm/v1/worker/gpu/model_runner.py": "174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce",
    "vllm/v1/engine/output_processor.py": "e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329",
}
ADD_ANCHOR = '''                self.sampler.add_request(
                    req_index, prompt_len, new_req_data.sampling_params
                )
'''
ADD_INSERT = '''                if __import__("os").environ.get("GRPO_LAB_CAPTURE_DIR"):
                    from vllm30_v2_capture_tap_v1 import register
                    register(self, new_req_data)
'''
POST_ANCHOR = '''        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
'''
POST_INSERT = '''        if (__import__("os").environ.get("GRPO_LAB_CAPTURE_DIR")
                and getattr(self, "_grpo_v2_requests", None)):
            from vllm30_v2_capture_tap_v1 import capture_postprocess
            capture_postprocess(self, input_batch, async_output, grammar_output)
'''
TERMINAL_ANCHOR = "            # Free completed requests.\n            if finish_reason is not None:\n"
TERMINAL_INSERT = '''                if __import__("os").environ.get("GRPO_LAB_CAPTURE_DIR"):
                    from vllm30_v2_capture_tap_v1 import native_terminal
                    native_terminal(req_state, finish_reason, stop_reason)
'''


def _once(source, anchor, addition):
    if source.count(anchor) != 1:
        raise ValueError(f"source anchor count {source.count(anchor)}; expected one")
    return source.replace(anchor, anchor + addition, 1)


def render(source_root):
    source_root = Path(source_root)
    result = {}
    for relative, digest in PINS.items():
        raw = (source_root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"source SHA256 differs: {relative}")
        result[relative] = raw.decode()
    worker = "vllm/v1/worker/gpu/model_runner.py"
    terminal = "vllm/v1/engine/output_processor.py"
    result[worker] = _once(result[worker], ADD_ANCHOR, ADD_INSERT)
    result[worker] = _once(result[worker], POST_ANCHOR, POST_INSERT)
    result[terminal] = _once(result[terminal], TERMINAL_ANCHOR, TERMINAL_INSERT)
    for relative, source in result.items():
        compile(source, relative, "exec")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    allowed = Path(__file__).resolve().parent
    if args.output_root.resolve().parent != allowed or args.output_root.exists():
        raise ValueError("output must be a new lab adapters subdirectory")
    result = render(args.source_root)
    args.output_root.mkdir(mode=0o700)
    for relative, source in result.items():
        path = args.output_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        path.chmod(0o600)
        print(path)


if __name__ == "__main__":
    main()
