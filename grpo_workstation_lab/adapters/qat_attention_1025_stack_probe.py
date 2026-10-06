"""One-shot stack and operation boundaries for the frozen 1,025-token forward."""

import argparse
import faulthandler
import json
import os
from pathlib import Path
import signal
import time
import traceback

import qat_attention_1025_probe as base
from qat_attention_1025_trace_probe import install_layer_trace


def install_operation_trace(policy, emit):
    """Bracket q/v modules and the installed SDPA call without CUDA sync."""
    import torch.nn.functional as functional
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.models.gemma4.modeling_gemma4 import ALL_ATTENTION_FUNCTIONS

    if ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None) is not sdpa_attention_forward:
        raise RuntimeError("Installed Gemma4 SDPA interface changed")
    if "scaled_dot_product_attention" not in sdpa_attention_forward.__code__.co_names:
        raise RuntimeError("Installed SDPA call site changed")
    layers = list(policy.text_model.layers)
    if len(layers) != 60:
        raise RuntimeError("Expected exactly 60 text layers")
    original_sdpa = functional.scaled_dot_product_attention
    active = []
    handles = []

    def mark(operation, event, layer):
        emit({"boundary": operation, "event": event, "layer": layer,
              "monotonic_ns": time.monotonic_ns()})

    def entering(index):
        def hook(_module, _args, _kwargs):
            active.append(index)
        return hook

    def leaving(index):
        def hook(_module, _args, _kwargs, _output):
            if not active or active.pop() != index:
                raise RuntimeError("Attention scope mismatch")
        return hook

    def projection_pre(name, index):
        def hook(_module, _args):
            mark(name, "enter", index)
        return hook

    def projection_post(name, index):
        def hook(_module, _args, _output):
            mark(name, "exit", index)
        return hook

    for index, layer in enumerate(layers):
        attention = layer.self_attn
        handles.append(attention.register_forward_pre_hook(entering(index), with_kwargs=True))
        handles.append(attention.register_forward_hook(leaving(index), with_kwargs=True))
        for name in ("q_proj", "v_proj"):
            projection = getattr(attention, name, None)
            if projection is None:
                continue  # Gemma4 shared-KV or alternative-attention layers have no v_proj.
            handles.append(projection.register_forward_pre_hook(projection_pre(name, index)))
            handles.append(projection.register_forward_hook(projection_post(name, index)))

    def traced_sdpa(*args, **kwargs):
        if not active:
            raise RuntimeError("SDPA call outside a traced Gemma4 attention layer")
        index = active[-1]
        mark("sdpa_call", "enter", index)
        try:
            return original_sdpa(*args, **kwargs)
        finally:
            mark("sdpa_call", "exit", index)

    functional.scaled_dot_product_attention = traced_sdpa

    def close():
        functional.scaled_dot_product_attention = original_sdpa
        for handle in handles:
            handle.remove()

    return close


def run(args):
    if args.phase != "forward":
        raise ValueError("Only the frozen forward phase is permitted")
    base.validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    original_init = base.init_qat_fsdp2_policy
    closures = []
    with (args.output_dir / f"trace_rank_{rank}.jsonl").open("x") as trace, \
            (args.output_dir / f"stack_rank_{rank}.txt").open("x") as stack:
        def emit(row):
            trace.write(json.dumps({"rank": rank, **row}, sort_keys=True) + "\n")
            trace.flush()

        def traced_init(policy, model_path):
            loaded = original_init(policy, model_path)
            layer_handles = install_layer_trace(loaded[0], emit)
            closures.append(lambda: [handle.remove() for handle in layer_handles])
            closures.append(install_operation_trace(loaded[0], emit))
            emit({"event": "trace_installed", "layer_count": 60,
                  "monotonic_ns": time.monotonic_ns()})
            return loaded

        # C-level faulthandler can dump while Python is blocked in a native call.
        # The parent sends SIGUSR1 at most once per live rank after a stall.
        faulthandler.register(signal.SIGUSR1, file=stack, all_threads=True, chain=False)
        emit({"event": "stack_signal_ready", "signal": "SIGUSR1", "pid": os.getpid(),
              "monotonic_ns": time.monotonic_ns()})
        base.init_qat_fsdp2_policy = traced_init
        try:
            result = base.run(args)
            emit({"event": "trace_complete", "monotonic_ns": time.monotonic_ns()})
            return result
        finally:
            base.init_qat_fsdp2_policy = original_init
            faulthandler.unregister(signal.SIGUSR1)
            for close in reversed(closures):
                close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=base.BASE)
    parser.add_argument("--phase", choices=("forward",), default="forward")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    args.forward_receipt = None
    try:
        result = run(args)
        with (args.output_dir / f"rank_{result['rank']}.json").open("x") as output:
            json.dump(result, output, indent=2, sort_keys=True)
            output.write("\n")
        print(json.dumps(result, sort_keys=True), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "qat_attention_1025_stack_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "error": str(exc),
                          "traceback": traceback.format_exc(limit=8)}), flush=True)
        raise


if __name__ == "__main__":
    main()
