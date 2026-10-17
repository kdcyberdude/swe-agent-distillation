"""Bounded, cold-cache Gemma vLLM baseline; launch through gpu_queue.py.

Keep model processes in the queue's process group so its timeout and leases
cover every child. Timing runs and instrumented profile runs are separate.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("gemma-4-E2B-it", "gemma-4-31b-it-qat-w4a16-ct")
SCENARIOS = (("short", 1024, 1, 128), ("batch", 4096, 6, 128),
             ("long", 31488, 1, 128))


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def barrier(args, stage):
    if args.barrier_path is None:
        return
    (args.barrier_path / f"{stage}.{args.replica_index}").touch(exist_ok=False)
    deadline = time.monotonic() + 600
    while not all((args.barrier_path / f"{stage}.{i}").exists() for i in range(args.replica_count)):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Replica barrier failed: {stage}")
        time.sleep(.002)


def aggregate_replicas(directories):
    rows = []
    for name, _, _, _ in SCENARIOS:
        for sample in sorted(directories[0].glob(f"{name}.[0-9]*.json")):
            replies = [json.loads((directory / sample.name).read_text()) for directory in directories]
            span = max(r["finished_monotonic"] for r in replies) - min(r["started_monotonic"] for r in replies)
            tokens = sum(r["output_tokens"] for r in replies)
            rows.append({"sample": sample.name, "cluster_wall_seconds": span,
                         "cluster_output_tokens": tokens, "cluster_tokens_per_second": tokens / span})
    return rows


def summarize(outputs, wall):
    tokens = sum(len(o["token_ids"]) for o in outputs)
    if wall <= 0 or not tokens:
        raise ValueError("A timing sample must contain generated tokens")
    metrics = [o["metrics"] for o in outputs]
    if any(m["is_corrupted"] for m in metrics):
        raise ValueError("vLLM reported corrupted logits")
    decode = [m["last_token_ts"] - m["first_token_ts"] for m in metrics]
    if any(d <= 0 for d in decode):
        raise ValueError("Missing decode timestamps")
    return {"wall_seconds": wall, "output_tokens": tokens,
            "output_tokens_per_second": tokens / wall,
            "median_ttft_seconds": statistics.median(m["first_token_latency"] for m in metrics),
            "median_prefill_seconds": statistics.median(
                m["first_token_ts"] - m["scheduled_ts"] for m in metrics),
            "median_decode_tokens_per_second": statistics.median(
                (len(o["token_ids"]) - 1) / d for o, d in zip(outputs, decode)),
            "preemptions": sum(m["num_preemptions"] for m in metrics)}


def make_prompts(tokenizer, length, count):
    # Public problem statements only; never read reference fixes or test patches.
    tasks = [json.loads(line) for line in (ROOT / "data/tasks.jsonl").read_text().splitlines()]
    corpus = "\n".join(t["problem_statement"] for t in tasks[:24])
    result = []
    for index in range(count):
        header = f"Request {index}. Review these software issues and explain a concrete fix.\n"
        ids = tokenizer.encode(header + corpus, add_special_tokens=False)
        result.append({"prompt_token_ids": [tokenizer.bos_token_id] +
                       (ids * ((length - 1) // len(ids) + 1))[:length - 1]})
    return result


def case_scenarios(cohort, replica_index=0):
    if cohort == "small-weighted":
        from inference_small_routing import COUNTS
        if not 0 <= replica_index < 6:
            raise ValueError("Use the six comparison replicas")
        counts = [COUNTS[length][replica_index] for _, length, _, _ in SCENARIOS]
    elif cohort == "large-dp3-control":
        counts = (3, 6, 3)
    elif cohort == "large-dp3-replica":
        counts = (1, 2, 1)
    else:
        return SCENARIOS
    return [(name, length, count, generated)
            for (name, length, _, generated), count in zip(SCENARIOS, counts)]


def case_prompts(tokenizer, length, count, cohort, replica_index):
    shards = 3 if cohort == "large-dp3-replica" else 1
    prompts = make_prompts(tokenizer, length, count * shards)
    return prompts[replica_index::shards] if shards == 3 else prompts


def serialize(output):
    completion = output.outputs[0]
    return {"token_ids": list(completion.token_ids), "text": completion.text,
            "finish_reason": completion.finish_reason,
            "metrics": asdict(output.metrics) if output.metrics is not None else None,
            "logprobs": [{str(k): v.logprob for k, v in row.items()}
                         for row in completion.logprobs] if completion.logprobs else None}


def chat_prompt(tokenizer, text):
    return {"prompt_token_ids": tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=False)}


def run(args):
    if args.mirage_spec:
        os.environ["GEMMA_MIRAGE_SPEC"] = str(args.mirage_spec.resolve())
        sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = ROOT / "models" / args.model
    weighted = args.cohort == "small-weighted"
    if weighted and (args.model != MODELS[0] or args.tp != 1 or args.pp != 1):
        raise ValueError("Weighted request routing uses only E2B TP1 replicas")
    config = dict(model=str(model), dtype="bfloat16", kv_cache_dtype="auto",
                  tensor_parallel_size=args.tp, pipeline_parallel_size=args.pp,
                  max_model_len=32768, max_num_seqs=8 if weighted else 6,
                  max_num_batched_tokens=args.prefill_chunk_tokens,
                  gpu_memory_utilization=args.gpu_memory_utilization, language_model_only=True,
                  enable_prefix_caching=False, seed=42, disable_log_stats=False)
    if args.adaptive_prefill:
        if args.prefill_chunk_tokens != 2048:
            raise ValueError("Adaptive admission preserves the stock2048-token model buffers")
        config["scheduler_cls"] = "inference_scheduler.AdaptivePrefillScheduler"
        os.environ["GEMMA_PREFILL_SCHEDULER_AUDIT"] = str(output / "scheduler_audit.jsonl")
    if args.small_fast_prefill and args.model == MODELS[0]:
        config["kv_sharing_fast_prefill"] = True
    if args.disable_custom_all_reduce:
        config["disable_custom_all_reduce"] = True
    if args.mirage_spec:
        config["worker_cls"] = "benchmarks.training_perf.inference_mirage_worker.MirageWorker"
    if args.profile or args.collect_profile:
        config["profiler_config"] = dict(profiler="torch", torch_profiler_dir=str(output / "traces"),
                                       torch_profiler_with_stack=False)
    write(output / "provenance.json", {
        "config": config, "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
        "versions": {k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers", "triton")},
        "source_sha256": sha(Path(__file__)), "model_config_sha256": sha(model / "config.json"),
        "mirage_spec_sha256": sha(args.mirage_spec) if args.mirage_spec else None,
        "cohort": args.cohort,
        "weights": [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                    for p in sorted(model.glob("*.safetensors"))],
        "scope": "Text inference, original checkpoint and BF16 KV cache; no adapters or speculative decoding."})
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    llm = LLM(**config)
    fixed = SamplingParams(temperature=0, max_tokens=128, min_tokens=128, ignore_eos=True)
    llm.generate(make_prompts(tokenizer, 512, 1), fixed, use_tqdm=False)
    if args.profile:
        llm.start_profile()
        llm.generate(make_prompts(tokenizer, 1024, 1),
                     SamplingParams(temperature=0, max_tokens=16, ignore_eos=True), use_tqdm=False)
        llm.stop_profile()
        return
    for name, length, count, generated in case_scenarios(args.cohort, args.replica_index):
        if weighted:
            from inference_small_routing import shard
            ids, prompts = shard(tokenizer, length, args.replica_index)
            write(output / f"{name}.global_ids.json", ids)
        else:
            prompts = case_prompts(tokenizer, length, count, args.cohort, args.replica_index)
        write(output / f"{name}.prompts.json", prompts)
        # Warm each scheduler/graph shape; prefix caching is disabled explicitly.
        if count:
            llm.generate(prompts, fixed, use_tqdm=False)
        barrier(args, f"{name}.warm")
        for repeat in range(args.repeats):
            barrier(args, f"{name}.{repeat}.start")
            began = time.monotonic()
            replies = llm.generate(prompts, fixed, use_tqdm=False) if count else []
            elapsed = time.monotonic() - began
            replies = [serialize(reply) for reply in replies]
            stats = summarize(replies, elapsed) if count else {
                "wall_seconds": elapsed, "output_tokens": 0, "output_tokens_per_second": None,
                "median_ttft_seconds": None, "median_prefill_seconds": None,
                "median_decode_tokens_per_second": None, "preemptions": 0, "idle": True}
            sample = {"scenario": name, "repeat": repeat, "prompt_tokens": length,
                      "concurrency": count, "requested_output_tokens": generated,
                      "started_monotonic": began, "finished_monotonic": began + elapsed,
                      **stats, "replies": replies}
            write(output / f"{name}.{repeat}.json", sample)
            print(json.dumps({k: v for k, v in sample.items() if k != "replies"}), flush=True)
            barrier(args, f"{name}.{repeat}.end")
        if args.mirage_spec:
            llm.collective_rpc("mirage_report", timeout=120,
                               args=(str(output / "operation_inputs" / name),))
    quality = ["Compute 17 * 23. Give the number and explain your calculation.",
               "Write a Python function that returns the first duplicate in a list, or None.",
               "Explain why a mutable default argument in Python can cause a bug and show a fix."]
    prompts = [chat_prompt(tokenizer, prompt) for prompt in quality]
    write(output / "quality.prompts.json", prompts)
    replies = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=128, logprobs=5), use_tqdm=False)
    write(output / "quality.json", [serialize(reply) for reply in replies])
    write(output / "measurements_complete.json", {"timing_repeats": args.repeats,
                                                "quality_probes": len(quality)})
    barrier(args, "quality.end")
    if args.collect_profile:
        # All timing samples finish across the six replicas before CUPTI starts.
        for name, length in (("short", 1024), ("long", 31488)):
            llm.start_profile(profile_prefix=name)
            llm.generate(make_prompts(tokenizer, length, 1),
                         SamplingParams(temperature=0, max_tokens=16, ignore_eos=True), use_tqdm=False)
            llm.stop_profile()


def suite(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.cohort == "small-weighted" and args.models != "small":
        raise ValueError("Weighted request routing compares only the small model")
    uuids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(uuids) != 6 or any(not u.startswith("GPU-") for u in uuids):
        raise ValueError("Suite requires the queue's six explicit GPU UUIDs")
    # The small model fits each card; six independent replicas avoid distributing
    # its cross-layer shared KV across pipeline stages. Large uses native PP6.
    plans = [[(MODELS[0], [u], 1, 1, f"small-gpu{i}") for i, u in enumerate(uuids)],
             [(MODELS[1], uuids, args.large_tp, 6 // args.large_tp,
               f"large-tp{args.large_tp}-pp{6 // args.large_tp}" if args.large_tp != 1 else "large-pp6")]]
    if args.large_layout == "dp3":
        if args.models != "large" or args.large_tp != 1 or args.cohort != "standard":
            raise ValueError("DP3 uses only large TP1 replicas with its matched cohort")
        plans[1] = [(MODELS[1], [uuids[i]], 1, 1, f"large-dp3-gpu{i}") for i in (0, 1, 5)]
    if args.models == "small":
        plans = plans[:1]
    elif args.models == "large":
        plans = plans[1:]
    failures = []
    # AF_UNIX endpoints append UUIDs and must fit sockaddr_un.sun_path (107
    # bytes). The queue's nested TMPDIR is too long for vLLM's IPC sockets.
    ipc_root = Path(tempfile.mkdtemp(prefix="mi15-", dir="/alex/gemma_swe_artifacts"))
    write(output / "ipc.json", {"runtime_directory": str(ipc_root)})
    barrier_path = output / "replica-barriers"
    barrier_path.mkdir()
    for group in plans:
        children = []
        for model, devices, tp, pp, label in group:
            temporary = ipc_root / label
            temporary.mkdir()
            if len(str(temporary / ("x" * 36)).encode()) > 107:
                raise ValueError("vLLM IPC directory exceeds AF_UNIX path limit")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices),
                   "PYTHONDONTWRITEBYTECODE": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                   "MAX_JOBS": "1", "CMAKE_BUILD_PARALLEL_LEVEL": "1",
                   "TORCHINDUCTOR_COMPILE_THREADS": "1"}
            env.update(TMPDIR=str(temporary), VLLM_RPC_BASE_PATH=str(temporary))
            # Each engine gets its own cache; no shared active environment changes.
            for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                env[key] = str(output / "cache" / label / key)
            argv = [sys.executable, str(Path(__file__).resolve()), "run", "--model", model,
                    "--tp", str(tp), "--pp", str(pp), "--repeats", str(args.repeats),
                    "--output", str(output / label)]
            if args.profile:
                argv.append("--profile")
            if args.collect_profile:
                argv.append("--collect-profile")
            if args.small_fast_prefill:
                argv.append("--small-fast-prefill")
            if args.adaptive_prefill:
                argv.append("--adaptive-prefill")
            if args.disable_custom_all_reduce:
                argv.append("--disable-custom-all-reduce")
            if args.mirage_spec:
                argv += ["--mirage-spec", str(args.mirage_spec.resolve())]
            cohort = "large-dp3-replica" if args.large_layout == "dp3" else args.cohort
            argv += ["--cohort", cohort]
            argv += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
            argv += ["--prefill-chunk-tokens", str(args.prefill_chunk_tokens)]
            if len(group) > 1:
                argv += ["--barrier-path", str(barrier_path), "--replica-index", str(len(children)),
                         "--replica-count", str(len(group))]
            log = (output / f"{label}.log").open("w")
            children.append((label, subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        while any(child.poll() is None for _, child, _ in children):
            if any(child.poll() not in (None, 0) for _, child, _ in children):
                # Queue teardown kills the entire inherited process group,
                # including vLLM engine grandchildren, on this parent exit.
                raise RuntimeError("Replica failed; retain partial output and release queue job")
            time.sleep(.2)
        for label, child, log in children:
            code = child.returncode
            log.close()
            write(output / f"{label}.exit.json", {"exit_code": code})
            if code:
                failures.append(label)
        if len(group) > 1 and not failures and not args.profile:
            cluster = "large-dp3-cluster.json" if args.large_layout == "dp3" else "small-cluster.json"
            write(output / cluster, aggregate_replicas(
                [output / label for _, _, _, _, label in group]))
    write(output / "completion.json", {"failed": failures, "profile": args.profile})
    if failures:
        raise RuntimeError(f"Failed cases retained: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("suite", "run"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--collect-profile", action="store_true")
    parser.add_argument("--small-fast-prefill", action="store_true")
    parser.add_argument("--models", choices=("small", "large", "both"), default="both")
    parser.add_argument("--large-tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--large-layout", choices=("pp6", "dp3"), default="pp6")
    parser.add_argument("--gpu-memory-utilization", type=float, default=.8)
    parser.add_argument("--prefill-chunk-tokens", type=int, choices=(512, 2048, 8192), default=2048)
    parser.add_argument("--adaptive-prefill", action="store_true")
    parser.add_argument("--cohort", choices=("standard", "large-dp3-control", "large-dp3-replica", "small-weighted"), default="standard")
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--mirage-spec", type=Path)
    parser.add_argument("--barrier-path", type=Path)
    parser.add_argument("--replica-index", type=int, default=0)
    parser.add_argument("--replica-count", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (suite if args.action == "suite" else run)(args)


if __name__ == "__main__":
    main()
