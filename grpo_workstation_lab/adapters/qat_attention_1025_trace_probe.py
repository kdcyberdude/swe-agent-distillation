"""Separate per-layer trace for the guarded 1,025-token root-FSDP forward."""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

import qat_attention_1025_probe as base


def install_layer_trace(policy, emit):
    """Observe module boundaries without CUDA synchronization or collectives."""
    layers = list(policy.text_model.layers)
    if len(layers) != 60:
        raise RuntimeError("Expected exactly 60 FSDP-sharded text layers")
    handles = []
    starts = {}

    def pre(label, index, before=False):
        def hook(_module, _args, _kwargs):
            now = time.monotonic_ns()
            starts[(index, label)] = now
            emit({"boundary": label, "layer": index, "event": "enter",
                  "monotonic_ns": now, "prepend": before})
        return hook

    def post(label, index, start_label, before=False):
        def hook(_module, _args, _kwargs, _output):
            now = time.monotonic_ns()
            start = starts.pop((index, start_label), None)
            emit({"boundary": label, "layer": index, "event": "exit",
                  "monotonic_ns": now,
                  "elapsed_ms": None if start is None else (now - start) / 1e6,
                  "prepend": before})
        return hook

    for index, layer in enumerate(layers):
        # FSDP2 registers hooks during fully_shard(layer). These prepend and
        # append observations bracket that registration order, but are not
        # claimed to time NCCL directly.
        handles.append(layer.register_forward_pre_hook(
            pre("layer_prepend", index, True), with_kwargs=True, prepend=True))
        handles.append(layer.register_forward_pre_hook(
            pre("layer_after_registered_hooks", index), with_kwargs=True))
        handles.append(layer.register_forward_hook(
            post("layer_post_prepend", index, "layer_after_registered_hooks", True),
            with_kwargs=True, prepend=True))
        handles.append(layer.register_forward_hook(
            post("layer_post_after_registered_hooks", index, "layer_prepend"),
            with_kwargs=True))
        handles.append(layer.self_attn.register_forward_pre_hook(
            pre("attention", index), with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(
            post("attention", index, "attention"), with_kwargs=True))
    return handles


def run(args):
    if args.phase != "forward":
        raise ValueError("Trace proposal only permits the forward phase")
    base.validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    trace_path = args.output_dir / f"trace_rank_{rank}.jsonl"
    original_init = base.init_qat_fsdp2_policy
    handles = []
    with trace_path.open("x") as trace:
        def emit(row):
            trace.write(json.dumps({"rank": rank, **row}, sort_keys=True) + "\n")
            trace.flush()

        def traced_init(policy, model_path):
            loaded = original_init(policy, model_path)
            handles.extend(install_layer_trace(loaded[0], emit))
            emit({"event": "trace_installed", "layer_count": 60,
                  "monotonic_ns": time.monotonic_ns()})
            return loaded

        base.init_qat_fsdp2_policy = traced_init
        try:
            result = base.run(args)
            emit({"event": "trace_complete", "monotonic_ns": time.monotonic_ns()})
            return result
        finally:
            base.init_qat_fsdp2_policy = original_init
            for handle in handles:
                handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=base.BASE)
    parser.add_argument("--phase", choices=("forward",), default="forward")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.forward_receipt = None
    try:
        result = run(args)
        with (args.output_dir / f"rank_{result['rank']}.json").open("x") as output:
            json.dump(result, output, indent=2, sort_keys=True)
            output.write("\n")
        print(json.dumps(result, sort_keys=True), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "qat_attention_1025_trace_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "error": str(exc),
                          "traceback": traceback.format_exc(limit=8)}), flush=True)
        raise


if __name__ == "__main__":
    main()
