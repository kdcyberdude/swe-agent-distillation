"""Bounded mixed-size, three-turn actor-history replay with native prefix caching."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from inference_bench import ROOT, MODELS, serialize, sha, write
from inference_qwen import CHAT_TEMPLATE_KWARGS, engine_config, mtp_delta, validate_reasoning


def replay_config(spec, model, chunk, release_embedding=False, fp8_tiles=False):
    if model == "qwen":
        config = engine_config({**spec["qwen"], "prefill_chunk_tokens": chunk}, 1, 6)
    else:
        config = dict(model=str(ROOT / "models" / MODELS[model == "large"]), dtype="bfloat16",
            kv_cache_dtype="auto", tensor_parallel_size=1, pipeline_parallel_size=6 if model == "large" else 1,
            max_model_len=32768, max_num_seqs=6, max_num_batched_tokens=chunk,
            gpu_memory_utilization=.8, language_model_only=True, seed=42, disable_log_stats=False)
    config["enable_prefix_caching"] = True
    if release_embedding:
        if model != "large" or chunk != 2048 or fp8_tiles:
            raise ValueError("Memory-only candidate requires original large PP6 configuration")
        config["worker_cls"] = "inference_gemma_pp_memory.GemmaPipelineMemoryWorker"
    if fp8_tiles:
        if model != "qwen" or chunk != 2048:
            raise ValueError("FP8 decode tiles require original Qwen PP6 configuration")
        config["worker_cls"] = "inference_qwen_fp8_worker.QwenFp8TileWorker"
    return config


def sampling(qwen, length):
    if length < 1 or length > 31744:
        raise ValueError("Replay must preserve at least 1024 output tokens within total 32K")
    policy = dict(temperature=1., top_p=.95, top_k=20, min_p=0., presence_penalty=0.,
                  repetition_penalty=1., seed=42) if qwen else dict(temperature=0., seed=42)
    return {**policy, "max_tokens": min(2048, 32768 - length), "logprobs": 5}


def diagnostics(rows):
    by_key = {(r["policy"], r["turn"]): r for r in rows}
    result = []
    for turn in range(3):
        reference = by_key["cold_before", turn]
        for label in ("warm", "cold_after"):
            candidate = by_key[label, turn]
            pairs = []
            for left, right in zip(reference["replies"], candidate["replies"], strict=True):
                errors, sets_equal = [], True
                for a, b in zip(left["logprobs"] or [], right["logprobs"] or []):
                    sets_equal &= a.keys() == b.keys()
                    errors.extend(abs(a[k] - b[k]) for k in a.keys() & b.keys())
                pairs.append(dict(session_id=left["session_id"],
                    token_ids_identical=left["token_ids"] == right["token_ids"],
                    topk_sets_identical=sets_equal,
                    max_common_logprob_error=max(errors, default=None),
                    reference_finish_reason=left["finish_reason"], finish_reason=right["finish_reason"]))
            result.append(dict(policy=label, turn=turn, pairs=pairs))
    return result


def sync(args, stage):
    if args.replicas == 1:
        return
    path = args.output.parent / "barriers"
    (path / f"{stage}.{args.replica}").touch(exist_ok=False)
    deadline = time.monotonic() + 600
    while not all((path / f"{stage}.{i}").exists() for i in range(args.replicas)):
        if time.monotonic() > deadline:
            raise TimeoutError("Replay replica synchronization failed")
        time.sleep(.005)


def worker(args, spec):
    from vllm import LLM, SamplingParams
    data_path = Path(spec["data"][args.model])
    if sha(data_path) != spec["data_sha256"][args.model]:
        raise ValueError("Pinned actor histories changed")
    data = json.loads(data_path.read_text())
    if args.model == "qwen":
        for key in ("prepare_completion", "qualification_contract"):
            if sha(Path(spec["qwen"][key])) != spec["qwen"][f"{key}_sha256"]:
                raise ValueError("Pinned official Qwen prerequisite changed")
        validate_reasoning(spec["qwen"])
        if data.get("chat_template_kwargs") != CHAT_TEMPLATE_KWARGS:
            raise ValueError("Regenerate Qwen actor prompts with xhigh reasoning")
        prepared = json.loads(Path(spec["qwen"]["prepare_completion"]).read_text())
        if not prepared["verified"] or prepared["revision"] != spec["qwen"]["revision"]:
            raise ValueError("Official FP8 checkpoint was not verified")
    config = replay_config(spec, args.model, args.chunk, args.release_pp_embedding, bool(args.fp8_tiles_spec))
    for name in ("tokenizer", "tokenizer_config"):
        if sha(Path(config["model"]) / f"{name}.json") != data[f"{name}_sha256"]:
            raise ValueError("Model tokenizer differs from replay tokenizer")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.release_pp_embedding:
        os.environ["GEMMA_PP_MEMORY_AUDIT"] = str(args.output / "memory_audit")
    if args.fp8_tiles_spec:
        os.environ["GEMMA_QWEN_FP8_TILES_SPEC"] = str(args.fp8_tiles_spec.resolve())
    sessions = data["sessions"] if args.replicas == 1 else [data["sessions"][args.replica]]
    write(args.output / "provenance.json", dict(config=config, data_sha256=sha(data_path),
        chat_template_kwargs=data.get("chat_template_kwargs", dict(enable_thinking=False)),
        model_config_sha256=sha(Path(config["model"]) / "config.json"),
        session_ids=[s["session_id"] for s in sessions],
        versions={k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers", "triton")},
        CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"],
        VLLM_ENABLE_V1_MULTIPROCESSING=os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"],
        weights=[dict(name=p.name, bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                 for p in sorted(Path(config["model"]).glob("*.safetensors"))],
        scope=data["scope"]))
    llm = LLM(**config)
    scheduler = llm.llm_engine.engine_core.engine_core.scheduler
    manager = scheduler.kv_cache_manager
    cache = llm.llm_engine.vllm_config.cache_config
    write(args.output / "resolved_cache.json", dict(
        cache={key: getattr(cache, key) for key in ("block_size", "mamba_block_size", "mamba_cache_mode",
            "mamba_cache_dtype", "mamba_ssm_cache_dtype", "prefix_cache_retention_interval")},
        scheduler_block_size=scheduler.block_size, hash_block_size=scheduler.hash_block_size,
        eagle_group_ids=sorted(manager.coordinator.eagle_group_ids),
        cache_hit_alignment_tokens=getattr(manager.coordinator, "_cache_hit_alignment_tokens", None),
        num_blocks=manager.kv_cache_config.num_blocks,
        groups=[dict(type=type(g.kv_cache_spec).__name__, block_size=g.kv_cache_spec.block_size,
                     is_eagle_group=g.is_eagle_group, layers=g.layer_names)
                for g in manager.kv_cache_config.kv_cache_groups]))
    warmup = sessions[0]["turns"][0]["prompt_token_ids"][:512]
    llm.generate([{"prompt_token_ids": warmup}], SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)
    rows = []
    for policy in ("cold_before", "warm", "cold_after"):
        if not llm.reset_prefix_cache():
            raise RuntimeError("Cache reset failed between replay policies")
        for turn in range(3):
            if policy != "warm" and not llm.reset_prefix_cache():
                raise RuntimeError("Cold reference must start with an empty cache")
            prompts = [{"prompt_token_ids": s["turns"][turn]["prompt_token_ids"]} for s in sessions]
            params = [sampling(args.model == "qwen", len(p["prompt_token_ids"])) for p in prompts]
            sync(args, f"{policy}.{turn}.start")
            before = [asdict(m) for m in llm.get_metrics()]
            began = time.monotonic()
            replies = llm.generate(prompts, [SamplingParams(**p) for p in params], use_tqdm=False)
            finished = time.monotonic()
            after = [asdict(m) for m in llm.get_metrics()]
            serialized = []
            for session, reply, param in zip(sessions, replies, params, strict=True):
                row = serialize(reply)
                if not row["token_ids"] or row["metrics"] is None or row["metrics"]["is_corrupted"]:
                    raise ValueError("Replay requires finite, timed, nonempty generation")
                if type(reply.num_cached_tokens) is not int or not 0 <= reply.num_cached_tokens <= len(reply.prompt_token_ids):
                    raise ValueError("Cache reuse must be measured, never inferred from missing counters")
                row.update(session_id=session["session_id"], num_cached_tokens=reply.num_cached_tokens,
                           prompt_tokens=len(reply.prompt_token_ids), sampling_parameters=param)
                serialized.append(row)
            row = dict(policy=policy, turn=turn, started_monotonic=began, finished_monotonic=finished,
                wall_seconds=finished - began, replies=serialized, metrics_before=before, metrics_after=after,
                mtp=mtp_delta(before, after) if args.model == "qwen" else None)
            write(args.output / f"{policy}.{turn}.json", row)
            print(json.dumps(dict(policy=policy, turn=turn, wall_seconds=finished - began,
                lengths=[r["prompt_tokens"] for r in serialized],
                cached=[r["num_cached_tokens"] for r in serialized],
                output_tokens=[len(r["token_ids"]) for r in serialized],
                preemptions=[r["metrics"]["num_preemptions"] for r in serialized])), flush=True)
            rows.append(row)
            sync(args, f"{policy}.{turn}.end")
    write(args.output / "diagnostics.json", diagnostics(rows))
    if args.fp8_tiles_spec:
        write(args.output / "actual_activation_audit.json", llm.collective_rpc(
            "fp8_report", args=(str(args.output / "actual_activation_audit"),)))
    write(args.output / "completion.json", dict(completed=True, promoted=False,
        requests=9 * len(sessions), natural_eos=True, output_cap=2048,
        scope="Replay performance and cached/cleared output diagnostics; no task-success claim."))


def suite(args, spec):
    if os.environ["CUDA_VISIBLE_DEVICES"].split(",") != spec["gpu_uuids"]:
        raise ValueError("Reserve exactly physical GPUs 0–5, excluding GPU6")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "barriers").mkdir()
    ipc = Path(tempfile.mkdtemp(prefix="tr15-", dir="/alex/gemma_swe_artifacts"))
    write(args.output / "ipc.json", dict(runtime_directory=str(ipc)))
    children = []
    count = 6 if args.model == "small" else 1
    for index in range(count):
        temporary = ipc / str(index)
        temporary.mkdir()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": spec["gpu_uuids"][index] if count == 6 else ",".join(spec["gpu_uuids"]),
            "TMPDIR": str(temporary), "VLLM_RPC_BASE_PATH": str(temporary), "PYTHONDONTWRITEBYTECODE": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MAX_JOBS": "1", "CMAKE_BUILD_PARALLEL_LEVEL": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1"}
        for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
            env[key] = str(args.output / "cache" / str(index) / key)
        command = [sys.executable, str(Path(__file__).resolve()), "worker", "--spec", str(args.spec),
                   "--model", args.model, "--chunk", str(args.chunk), "--replica", str(index),
                   "--replicas", str(count), "--output", str(args.output / f"engine{index}")]
        if args.release_pp_embedding:
            command.append("--release-pp-embedding")
        if args.fp8_tiles_spec:
            command += ["--fp8-tiles-spec", str(args.fp8_tiles_spec.resolve())]
        log = (args.output / f"engine{index}.log").open("w")
        children.append((subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    deadline = time.monotonic() + 1500
    while any(p.poll() is None for p, _ in children):
        if any(p.poll() not in (None, 0) for p, _ in children):
            raise RuntimeError("Replay worker failed; preserve partial records and release the queue group")
        if time.monotonic() > deadline:
            raise TimeoutError("Bounded replay exceeded 1500s")
        time.sleep(.2)
    for process, log in children:
        log.close()
        if process.returncode:
            raise RuntimeError("Replay worker failed")
    fleet = []
    for policy in ("cold_before", "warm", "cold_after"):
        for turn in range(3):
            rows = [json.loads((args.output / f"engine{i}/{policy}.{turn}.json").read_text()) for i in range(count)]
            span = max(r["finished_monotonic"] for r in rows) - min(r["started_monotonic"] for r in rows)
            replies = [reply for row in rows for reply in row["replies"]]
            fleet.append(dict(policy=policy, turn=turn, fleet_wall_seconds=span,
                generated_tokens=sum(len(r["token_ids"]) for r in replies),
                prompt_tokens=sum(r["prompt_tokens"] for r in replies),
                cached_tokens=sum(r["num_cached_tokens"] or 0 for r in replies),
                preemptions=sum(r["metrics"]["num_preemptions"] for r in replies),
                ttft_seconds=[r["metrics"]["first_token_latency"] for r in replies],
                output_limited=sum(r["finish_reason"] == "length" for r in replies)))
    write(args.output / "fleet.json", fleet)
    write(args.output / "completion.json", dict(completed=True, model=args.model, requests=54,
        prefix_caching=True, promoted=False, output_cap=2048))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("suite", "worker"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model", choices=("small", "large", "qwen"), required=True)
    parser.add_argument("--chunk", type=int, choices=(512, 2048), default=2048)
    parser.add_argument("--replica", type=int, default=0)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--release-pp-embedding", action="store_true")
    parser.add_argument("--fp8-tiles-spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    (suite if args.action == "suite" else worker)(args, spec)
