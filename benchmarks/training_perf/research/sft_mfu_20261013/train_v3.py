"""Bounded six-GPU E2B SFT screens using the retained natural 32K batch."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PERF = RESEARCH.parent
ROOT = PERF.parents[1]
INPUTS = RESEARCH / "e2b-sft-32k-context-resume-20261011-long-e2b-v1.json"
TOKENS = [32140, 32101, 32212, 32142, 32078, 32157]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


@contextmanager
def local_window(torch, gemma, candidate="native_window"):
    """Only the fixed unpadded causal512 fixture may use this binding."""
    path = HERE / "hybrid_attention_v2.py" if candidate == "hybrid" else RESEARCH / "baseline32k-small-sft-window-attention-operation-v1.py"
    operation = load(path, "sft_mfu_" + candidate)
    attention = None if candidate == "hybrid" else operation.create(torch, enabled=True)
    registry = gemma.ALL_ATTENTION_FUNCTIONS
    original = registry["sdpa"]
    if "sdpa" in registry._local_mapping:
        raise ValueError("An existing local SDPA override owns the registry")
    calls = {"local": 0, "global": 0}

    def forward(module, query, key, value, attention_mask, dropout=0., scaling=None, **kwargs):
        kind = "local" if module.is_sliding else "global"
        calls[kind] += 1
        if kind == "global":
            return original(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        if (module.head_dim != 256 or module.sliding_window != 512 or not module.is_causal
                or dropout != 0 or scaling != 1.0 or kwargs.get("softcap") is not None
                or kwargs.get("position_bias") is not None or kwargs.get("output_attentions", False)
                or attention_mask is None or attention_mask.requires_grad
                or list(attention_mask.shape) != [1, 1, query.shape[2], query.shape[2]]):
            raise ValueError("Only the fixed unpadded local causal512 attention contract is supported")
        if candidate == "hybrid":
            return operation.create(torch, mask=attention_mask, enabled=True)(query, key, value), None
        return attention(query, key, value), None

    registry["sdpa"] = forward
    try:
        yield calls
    finally:
        if registry["sdpa"] is not forward:
            raise RuntimeError("Owned SDPA override changed during training")
        del registry["sdpa"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=("baseline", "native_window", "hybrid"), default="baseline")
    parser.add_argument("--attention-cache", action="store_true", help="Cache native outputs for the hybrid candidate's last sixteen local layers")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-rank", type=int, default=2)
    parser.add_argument("--seconds", type=int, choices=(600,))
    parser.add_argument("--observed", action="store_true", help="Use the sustained controller's common-window observer and collector gate")
    parser.add_argument("--snapshot-update17", action="store_true", help="Retain rank2 Adam/adapter state inside measured update17")
    parser.add_argument("--fine-observer", action="store_true", help="Use real groups of five forward layers, attention VJPs and frozen MLP VJPs")
    parser.add_argument("--screen-updates", type=int, choices=(2,), help="Diagnostic observed two-update screen; never qualifies600")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 32 or not 0 <= args.profile_rank < 6:
        parser.error("Use 1–32 measured updates and a profile rank from 0–5")
    if args.seconds and (args.repeats != 1 or args.profile):
        parser.error("The continuous600 run determines its update count and excludes an active profiler")
    if args.observed and not args.seconds:
        parser.error("The common-window observer requires --seconds 600")
    if args.attention_cache and args.candidate != "hybrid":
        parser.error("The selective attention cache requires --candidate hybrid")
    if args.snapshot_update17 and not args.observed:
        parser.error("The update17 snapshot requires the observed sustained run")
    if args.fine_observer and not args.observed:
        parser.error("The fine observer requires the observed sustained run")
    if args.screen_updates and (not args.observed or not args.fine_observer or args.snapshot_update17):
        parser.error("The two-update screen requires observed fine capture and excludes update17 export")
    sys.path[:0] = [str(PERF), str(RESEARCH), str(ROOT / "benchmarks")]
    from gpu_queue import UUIDS
    rank = int(os.environ.get("LOCAL_RANK", -1))
    if (int(os.environ.get("WORLD_SIZE", 0)) != 6 or rank not in range(6)
            or os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") != list(UUIDS)
            or os.environ.get("PYTORCH_ALLOC_CONF") != "expandable_segments:True"
            or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("CUBLAS_WORKSPACE_CONFIG")):
        raise ValueError("Launch through the queue on GPUs0–5 with the original expandable allocator and cuBLAS policy")
    fixture = json.loads(INPUTS.read_text())
    if [len(row["input_ids"]) for row in fixture["examples"]] != TOKENS:
        raise ValueError("The retained natural 32K fixture changed")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    output_budget = (4 if args.observed else 1) * 2**30
    if shutil.disk_usage(output).free < output_budget:
        raise ValueError("Insufficient free space on the output filesystem for this bounded run")
    source = RESEARCH / "baseline32k-native-sft-loop-v1.py" if args.seconds else PERF / "sft.py"
    chunks_path = RESEARCH / "baseline32k-small-sft-mlp-chunks-v1.py"
    sources = [Path(__file__), source, chunks_path, INPUTS]
    if args.candidate != "baseline":
        sources.append(HERE / "hybrid_attention_v2.py" if args.candidate == "hybrid" else RESEARCH / "baseline32k-small-sft-window-attention-operation-v1.py")
    if args.attention_cache:
        sources.append(HERE / "attention_cache.py")
    if args.snapshot_update17:
        sources.append(HERE / "checkpoint_snapshot.py")
    if args.fine_observer:
        sources.append(HERE / "fine_observer_v3.py")
    if args.observed:
        sources.extend([HERE / "sustained_v3.py", HERE / "energy_windows.py",
            RESEARCH / "baseline32k-large-SFT600-observer-query600-binding-v1.py",
            RESEARCH / "baseline32k-SFT600-observer-v1.py",
            RESEARCH / "baseline32k-event-completion-observer-v1.py"])
    write(output / f"rank{rank}.runner.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "rank": rank, "pid": os.getpid(),
        "candidate": args.candidate, "minimum_training_seconds": args.seconds,
        "attention_cache": args.attention_cache,
        "snapshot_update17": args.snapshot_update17,
        "fine_observer": args.fine_observer,
        "screen_updates": args.screen_updates,
        "requested_measured_updates": None if args.seconds else args.repeats,
        "output_budget_bytes": output_budget,
        "source_sha256": {str(path): sha(path) for path in sources},
        "profiled_measured_update": 1 if args.profile else None,
        "qualification": "screen only; exact common600/minute MFU, byte counters, and board energy require a joined observer",
    })
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Bounded SFT worker deadline")))
    signal.alarm(200 if args.screen_updates else 800 if args.seconds else 180 + 40 * (args.repeats - 1))
    parent = os.getppid()
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent or parent <= 1:
        raise RuntimeError("Unable to establish bounded rank parent-death teardown")
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    if str(torch.cuda.get_device_properties(rank).uuid).lower().removeprefix("gpu-") != UUIDS[rank].lower().removeprefix("gpu-"):
        raise ValueError("Physical GPU UUID differs from the queue allocation")
    cap = (30 if rank in (0, 1, 5) else 23) * 2**30
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(rank).total_memory, rank)
    if args.seconds and not args.observed and rank == 0:
        # This run has no passive collector. Satisfy the retained loop's startup
        # gate before it begins; future counter controllers own this gate instead.
        control = output / "pm_sync"
        control.mkdir(exist_ok=False)
        write(control / "config.json", {"token": "sft-mfu-no-passive-collector"})
        write(control / "release.json", {"token": "sft-mfu-no-passive-collector", "status": "ready"})
    native = load(source, "sft_mfu_native")
    if args.observed:
        measurement = load(HERE / "sustained_v3.py", "sft_mfu_sustained")
        native.main = measurement.bind_main(native.main, output, rank, UUIDS,
            snapshot_update17=args.snapshot_update17, fine_observer=args.fine_observer,
            screen_updates=args.screen_updates)
    chunks = load(chunks_path, "sft_mfu_mlp_chunks")
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    sys.argv = [str(source), "--model", "e2b", "--inputs", str(INPUTS), "--output", str(output),
                "--repeats", str(args.screen_updates or 1000) if args.seconds else str(args.repeats), "--trajectory",
                "--attention", "sdpa", "--activation-storage", "gpu", "--checkpoint-cache", "none"]
    if args.profile:
        sys.argv += ["--profile", "--profile-rank", str(args.profile_rank), "--profile-repetition", "1"]
    candidate = local_window(torch, gemma, args.candidate) if args.candidate != "baseline" else nullcontext(None)
    cache = (load(HERE / "attention_cache.py", "sft_mfu_attention_cache").binding(
                 torch, gemma, enabled=True, local_layer_count=16, max_output_bytes=2300 * 2**20)
             if args.attention_cache else nullcontext(None))
    try:
        with chunks.binding(torch, gemma, enabled=True), candidate as calls, cache as cache_metadata:
            native.main()
        if cache_metadata is not None and (cache_metadata["cached_output_bytes"] != 0
                or not cache_metadata["cached_forward_calls"]
                or cache_metadata["cached_forward_calls"] != cache_metadata["reused_forward_calls"]):
            raise RuntimeError("Attention cache did not consume every retained output exactly once")
        if rank == 0 and sum(path.stat().st_size for path in output.rglob("*") if path.is_file()) > output_budget:
            raise RuntimeError("Retained run output exceeded its declared bound")
        write(output / f"rank{rank}.runner-complete.json", {"rank": rank, "candidate": args.candidate,
              "attention_calls": calls, "attention_cache": cache_metadata})
    finally:
        signal.alarm(0)
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
