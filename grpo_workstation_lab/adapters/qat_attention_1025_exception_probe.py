"""Persist the active 1,025-token forward exception before distributed teardown."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

import qat_attention_1025_probe as base
import qat_attention_1025_stack_probe as stack


MAX_SECONDS = 900
_SECRET = re.compile(r"(?i)\b(password|secret|token|api[_-]?key)\b\s*[:=]\s*[^\s,;]+")


def exception_receipt(exc, rank, model_sha, origin="forward"):
    """Use bounded exception metadata; omit locals, environment, and tensor data."""
    reason = _SECRET.sub(r"\1=[REDACTED]", str(exc))[:2048]
    frames = traceback.extract_tb(exc.__traceback__)[-12:]
    return {
        "event": f"qat_attention_1025_{origin}_exception",
        "status": "failed",
        "phase": origin,
        "rank": rank,
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "monotonic_ns": time.monotonic_ns(),
        "exception_type": type(exc).__module__ + "." + type(exc).__qualname__,
        "reason": reason,
        "reason_truncated": len(str(exc)) > 2048,
        "frames": [{"file": Path(frame.filename).name, "line": frame.lineno,
                    "function": frame.name} for frame in frames],
        "source_sha256_from_manifest_unverified": model_sha,
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "optimizer_step": False,
        "full_65536_qualified": False,
    }


def run(args):
    if args.phase != "forward" or not 1 <= args.max_seconds <= MAX_SECONDS:
        raise ValueError("Only the forward phase with a 1..900-second deadline is permitted")
    base.validate_args(args)
    rank = int(os.environ["LOCAL_RANK"])
    model_sha = base.source_digest(args.base)
    import torch.distributed as dist

    original_destroy = dist.destroy_process_group
    original_sampled_mask = base.sampled_mask
    saved = False
    failure_origin = "pre_teardown"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask_trace = (args.output_dir / f"mask_sample_rank_{rank}.jsonl").open("x")

    def sampled_mask_with_boundary(*mask_args, **mask_kwargs):
        kind = mask_args[1] if len(mask_args) > 1 else mask_kwargs["kind"]
        def mark(event):
            mask_trace.write(json.dumps({"rank": rank, "kind": kind, "event": event,
                                         "monotonic_ns": time.monotonic_ns()}, sort_keys=True) + "\n")
            mask_trace.flush()
        mark("enter")
        try:
            result = original_sampled_mask(*mask_args, **mask_kwargs)
        except BaseException:
            mark("error")
            raise
        mark("exit")
        return result

    def save(exc, origin):
        nonlocal saved
        if saved:
            return
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f"{origin}_exception_rank_{rank}.json"
        with path.open("x") as output:
            json.dump(exception_receipt(exc, rank, model_sha, origin), output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        saved = True

    def destroy_after_receipt(*destroy_args, **destroy_kwargs):
        nonlocal failure_origin
        exc = sys.exc_info()[1]
        if exc is not None:
            failure_origin = "forward"
            try:
                save(exc, failure_origin)
            except OSError as write_error:
                print(f"rank {rank}: exception receipt write failed: {type(write_error).__name__}",
                      file=sys.stderr, flush=True)
        else:
            failure_origin = "teardown"
        result = original_destroy(*destroy_args, **destroy_kwargs)
        if exc is None:
            failure_origin = "post_teardown"
        return result

    dist.destroy_process_group = destroy_after_receipt
    base.sampled_mask = sampled_mask_with_boundary
    try:
        return stack.run(args)
    except Exception as exc:
        if not saved:
            try:
                save(exc, failure_origin)
            except OSError as write_error:
                print(f"rank {rank}: exception receipt write failed: {type(write_error).__name__}",
                      file=sys.stderr, flush=True)
        raise
    finally:
        dist.destroy_process_group = original_destroy
        base.sampled_mask = original_sampled_mask
        mask_trace.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=base.BASE)
    parser.add_argument("--phase", choices=("forward",), default="forward")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    args.forward_receipt = None
    result = run(args)
    with (args.output_dir / f"rank_{result['rank']}.json").open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
