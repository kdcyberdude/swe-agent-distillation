"""Bounded resident E2B32K SFT with opt-in qualified attention recipes."""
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
RESEARCH = HERE / "research"
PERF = HERE
ROOT = PERF.parents[1]
INPUTS = RESEARCH / "e2b-sft-32k-context-resume-20261011-long-e2b-v1.json"
INPUTS_SHA256 = "0c50d3602c63a73c8cca7c553625e6e307a3e71f2c24b6c14e5571e1b87d6fac"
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
def local_window(torch, gemma, candidate="hybrid"):
    """Only the fixed unpadded causal512 fixture may use this binding."""
    operation = load(HERE / ("small_sft_flash_attention.py" if candidate in ("fused", "bmm", "optimized")
                             else "small_sft_overlap_attention.py" if candidate == "overlap"
                             else "small_sft_attention.py"), "small_sft_attention")
    global_attention = (load(HERE / "small_sft_score_attention.py", "small_sft_score_attention").create(torch, enabled=True)
        if candidate == "optimized" else load(HERE / "small_sft_bmm_attention.py", "small_sft_bmm_attention").create(torch, enabled=True)
        if candidate == "bmm" else load(HERE / "small_sft_global_attention.py", "small_sft_global_attention").create(
        torch, splits=8 if torch.cuda.get_device_capability()[0] == 8 else 20 if candidate == "fused" else None,
        enabled=True) if candidate in ("overlap", "fused", "bmm", "optimized") else None)
    registry = gemma.ALL_ATTENTION_FUNCTIONS
    original = registry["sdpa"]
    if "sdpa" in registry._local_mapping:
        raise ValueError("An existing local SDPA override owns the registry")
    calls = {"local": 0, "global": 0}

    def forward(module, query, key, value, attention_mask, dropout=0., scaling=None, **kwargs):
        kind = "local" if module.is_sliding else "global"
        calls[kind] += 1
        if kind == "global":
            if global_attention is not None:
                if (attention_mask is not None or module.head_dim != 512 or not module.is_causal
                        or dropout != 0 or scaling != 1.0 or kwargs.get("softcap") is not None
                        or kwargs.get("position_bias") is not None or kwargs.get("output_attentions", False)):
                    raise ValueError("Only the fixed unpadded global causal attention contract is supported")
                return global_attention(query, key, value), None
            return original(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        if (module.head_dim != 256 or module.sliding_window != 512 or not module.is_causal
                or dropout != 0 or scaling != 1.0 or kwargs.get("softcap") is not None
                or kwargs.get("position_bias") is not None or kwargs.get("output_attentions", False)
                or attention_mask is None or attention_mask.requires_grad
                or list(attention_mask.shape) != [1, 1, query.shape[2], query.shape[2]]):
            raise ValueError("Only the fixed unpadded local causal512 attention contract is supported")
        return operation.create(torch, mask=attention_mask, enabled=True)(query, key, value), None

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
    parser.add_argument("--candidate", choices=("baseline", "hybrid", "overlap", "fused", "bmm", "optimized"), default="baseline")
    parser.add_argument("--attention-cache", action="store_true", help="Fused caches seven global outputs; hybrid/overlap also cache sixteen local outputs")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-rank", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 32 or not 0 <= args.profile_rank < 6:
        parser.error("Use 1–32 measured updates and a profile rank from 0–5")
    if args.attention_cache and args.candidate == "baseline":
        parser.error("The selective attention cache requires --candidate hybrid, overlap, fused, bmm or optimized")
    sys.path[:0] = [str(PERF), str(RESEARCH), str(ROOT / "benchmarks")]
    from gpu_queue import UUIDS
    rank = int(os.environ.get("LOCAL_RANK", -1))
    if (int(os.environ.get("WORLD_SIZE", 0)) != 6 or rank not in range(6)
            or os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") != list(UUIDS)
            or os.environ.get("PYTORCH_ALLOC_CONF") != "expandable_segments:True"
            or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("CUBLAS_WORKSPACE_CONFIG")):
        raise ValueError("Launch through the queue on GPUs0–5 with the original expandable allocator and cuBLAS policy")
    if sha(INPUTS) != INPUTS_SHA256:
        raise ValueError("The retained natural 32K fixture checksum changed")
    fixture = json.loads(INPUTS.read_text())
    if [len(row["input_ids"]) for row in fixture["examples"]] != TOKENS:
        raise ValueError("The retained natural 32K fixture changed")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    output_budget = 2**30
    if shutil.disk_usage(output).free < output_budget:
        raise ValueError("Insufficient free space on the output filesystem for this bounded run")
    source = PERF / "sft.py"
    chunks_path = RESEARCH / "baseline32k-small-sft-mlp-chunks-v1.py"
    sources = [Path(__file__), source, chunks_path, INPUTS]
    if args.candidate in ("overlap", "fused", "bmm", "optimized"):
        sources.extend([HERE / ("small_sft_flash_attention.py" if args.candidate in ("fused", "bmm", "optimized")
                                else "small_sft_overlap_attention.py"), HERE / ("small_sft_score_attention.py"
                                    if args.candidate == "optimized" else "small_sft_bmm_attention.py"
                                    if args.candidate == "bmm" else "small_sft_global_attention.py")])
        if args.candidate in ("fused", "bmm", "optimized"):
            sources.append(HERE / "small_sft_rmsnorm.py")
    elif args.candidate != "baseline":
        sources.append(HERE / "small_sft_attention.py")
    if args.candidate == "optimized":
        sources.extend([HERE / "small_sft_mlp_replay.py", HERE / "small_sft_bmm_attention.py"])
    if args.attention_cache:
        sources.append(HERE / ("small_sft_attention_cache23.py" if args.candidate in ("overlap", "fused", "bmm", "optimized")
                               else "small_sft_attention_cache.py"))
    write(output / f"rank{rank}.runner.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "rank": rank, "pid": os.getpid(),
        "candidate": args.candidate,
        "attention_cache": args.attention_cache,
        "requested_measured_updates": args.repeats,
        "output_budget_bytes": output_budget,
        "source_sha256": {str(path): sha(path) for path in sources},
        "profiled_measured_update": 1 if args.profile else None,
        "qualification": "provisional fixed-update screen; sustained MFU and training quality require separate evidence",
    })
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Bounded SFT worker deadline")))
    signal.alarm(180 + 40 * (args.repeats - 1))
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
    native = load(source, "sft_mfu_native")
    chunks = load(chunks_path, "sft_mfu_mlp_chunks")
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    sys.argv = [str(source), "--model", "e2b", "--inputs", str(INPUTS), "--output", str(output),
                "--repeats", str(args.repeats), "--trajectory",
                "--attention", "sdpa", "--activation-storage", "gpu", "--checkpoint-cache", "none"]
    if args.profile:
        sys.argv += ["--profile", "--profile-rank", str(args.profile_rank), "--profile-repetition", "1"]
    candidate = (local_window(torch, gemma, args.candidate) if args.candidate in ("overlap", "fused", "bmm", "optimized")
                 else local_window(torch, gemma) if args.candidate != "baseline" else nullcontext(None))
    cache = (load(HERE / ("small_sft_attention_cache23.py" if args.candidate in ("overlap", "fused", "bmm", "optimized")
                          else "small_sft_attention_cache.py"), "sft_mfu_attention_cache").binding(
                 torch, gemma, enabled=True, local_layer_count=0 if args.candidate in ("fused", "bmm", "optimized") else 16,
                 max_output_bytes=(2000 if args.candidate in ("fused", "bmm", "optimized") else 4200 if args.candidate == "overlap" else 2300) * 2**20)
             if args.attention_cache else nullcontext(None))
    normalizer = (load(HERE / "small_sft_rmsnorm.py", "small_sft_rmsnorm").binding(torch, gemma, enabled=True)
                  if args.candidate in ("fused", "bmm", "optimized") else nullcontext(None))
    chunks_scope = nullcontext(None) if args.candidate == "optimized" else chunks.binding(torch, gemma, enabled=True)
    mlp = (load(HERE / "small_sft_mlp_replay.py", "small_sft_mlp_replay").binding(torch, gemma, enabled=True)
           if args.candidate == "optimized" else nullcontext(None))
    try:
        with chunks_scope, candidate as calls, cache as cache_metadata, normalizer, mlp as mlp_metadata:
            native.main()
        if cache_metadata is not None and (cache_metadata["cached_output_bytes"] != 0
                or not cache_metadata["cached_forward_calls"]
                or cache_metadata["cached_forward_calls"] != cache_metadata["reused_forward_calls"]):
            raise RuntimeError("Attention cache did not consume every retained output exactly once")
        if rank == 0 and sum(path.stat().st_size for path in output.rglob("*") if path.is_file()) > output_budget:
            raise RuntimeError("Retained run output exceeded its declared bound")
        write(output / f"rank{rank}.runner-complete.json", {"rank": rank, "candidate": args.candidate,
              "attention_calls": calls, "attention_cache": cache_metadata,
              "mlp_replay": {k: v for k, v in mlp_metadata.items() if k != "outputs"} if mlp_metadata is not None else None})
    finally:
        signal.alarm(0)
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
