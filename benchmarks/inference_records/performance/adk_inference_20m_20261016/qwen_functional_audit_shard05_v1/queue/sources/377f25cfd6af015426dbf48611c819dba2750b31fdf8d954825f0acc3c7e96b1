"""Toggle native/tuned FP8 in one eager model, isolating fresh-engine variation."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import tempfile
import time

from inference_bench import serialize, sha, write
from inference_qwen import CHAT_TEMPLATE_KWARGS, engine_config, mtp_delta, validate_reasoning
from inference_qwen_fp8_tiles import tile


def toggle(wrapper, enabled):
    import torch
    # MultiprocExecutor passes WorkerWrapperBase to callable RPCs. Attribute
    # reads delegate, but assignment on that wrapper silently shadows the worker.
    worker = wrapper.worker
    if not worker.model_config.enforce_eager or not hasattr(worker, "fp8_enabled"):
        raise ValueError("Tile toggling is only valid without captured CUDA graphs")
    torch.cuda.synchronize()
    worker.fp8_enabled = enabled
    configs = worker.fp8_configs(5120, 17408, 128, 128)
    actual = configs[1] if configs else tile(64, 128)
    expected = worker.fp8_tables[5120, 17408][1] if enabled else tile(64, 128)
    if actual != expected or enabled and actual == tile(64, 128):
        raise ValueError("Underlying worker tile selector did not change as requested")
    return dict(rank=worker.parallel_config.rank, enabled=worker.fp8_enabled,
                worker_class=type(worker).__name__, actual_m1_down_tile=actual)


def equality(left, right):
    pairs = []
    for a, b in zip(left, right, strict=True):
        errors = [abs(x[k] - y[k]) for x, y in zip(a["logprobs"], b["logprobs"]) for k in x.keys() & y.keys()]
        same = a["token_ids"] == b["token_ids"]
        sets = all(x.keys() == y.keys() for x, y in zip(a["logprobs"], b["logprobs"]))
        error = max(errors, default=None)
        finite = all(math.isfinite(v) for r in (a, b) for step in r["logprobs"] for v in step.values())
        complete = all(len(r["logprobs"]) == len(r["token_ids"]) for r in (a, b))
        pairs.append(dict(tokens_identical=same, topk_sets_identical=sets, max_common_logprob_error=error,
                          passed=finite and complete and same and sets and error is not None and error <= .0005))
    return pairs


def config(spec):
    result = engine_config(spec["qwen"], 1, 6)
    result.update(enable_prefix_caching=True, enforce_eager=True, async_scheduling=True,
                  worker_cls="inference_qwen_fp8_worker.QwenFp8TileWorker")
    return result


def run(args, spec):
    if os.environ["CUDA_VISIBLE_DEVICES"].split(",") != spec["gpu_uuids"]:
        raise ValueError("Reserve exactly physical0–5, exclude6")
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = Path(tempfile.mkdtemp(prefix="qc15-", dir="/alex/gemma_swe_artifacts"))
    os.environ.update(TMPDIR=str(ipc), VLLM_RPC_BASE_PATH=str(ipc), VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn", GEMMA_QWEN_FP8_TILES_SPEC=str(args.tiles.resolve()),
        PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MAX_JOBS="1",
        TORCHINDUCTOR_COMPILE_THREADS="1", TOKENIZERS_PARALLELISM="false")
    for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
        os.environ[key] = str(args.output / "cache" / key)
    from vllm import LLM, SamplingParams
    data_path = Path(spec["data"]["qwen"])
    if sha(data_path) != spec["data_sha256"]["qwen"]:
        raise ValueError("Pinned actor histories changed")
    for name in ("prepare_completion", "qualification_contract"):
        if sha(Path(spec["qwen"][name])) != spec["qwen"][f"{name}_sha256"]:
            raise ValueError("Pinned official checkpoint prerequisite changed")
    data = json.loads(data_path.read_text())
    validate_reasoning(spec["qwen"])
    if data.get("chat_template_kwargs") != CHAT_TEMPLATE_KWARGS:
        raise ValueError("Regenerate Qwen actor prompts with xhigh reasoning")
    settings = config(spec)
    write(args.output / "provenance.json", dict(config=settings, data_sha256=sha(data_path),
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS),
        tiles_sha256=sha(args.tiles), ipc=str(ipc),
        scope="One loaded eager engine, same input-audit buffers and native execution path in all phases. "
              "Only native FP8 tile selection toggles through collective RPC. Original xhigh/MTP4. "
              "Fixed128-output-token diagnostic; not natural stopping or closed-loop task quality."))
    llm = LLM(**settings)
    llm.generate([{"prompt_token_ids": data["sessions"][0]["turns"][0]["prompt_token_ids"][:512]}],
                 SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)
    all_rows, comparisons = {}, []
    for mode, policy in (("greedy", dict(temperature=0, seed=42)),
                         ("sampled", dict(temperature=1., top_p=.95, top_k=20, min_p=0.,
                             presence_penalty=0., repetition_penalty=1., seed=42))):
        for phase, enabled in (("native_before", False), ("tuned", True), ("native_after", False)):
            write(args.output / f"{mode}.{phase}.toggle.json", llm.collective_rpc(toggle, args=(enabled,)))
            if not llm.reset_prefix_cache():
                raise RuntimeError("Cache reset must separate causal phases")
            for turn in range(3):
                prompts = [{"prompt_token_ids": s["turns"][turn]["prompt_token_ids"]} for s in data["sessions"]]
                fixed = SamplingParams(**policy, max_tokens=128, min_tokens=128, ignore_eos=True, logprobs=5)
                before = [asdict(m) for m in llm.get_metrics()]
                began = time.monotonic()
                replies = llm.generate(prompts, fixed, use_tqdm=False)
                elapsed = time.monotonic() - began
                after = [asdict(m) for m in llm.get_metrics()]
                result = [serialize(r) for r in replies]
                if len(result) != 6 or any(len(r["token_ids"]) != 128 or r["metrics"]["is_corrupted"] for r in result):
                    raise ValueError("Causal timing requires all six complete finite128-token replies")
                row = dict(mode=mode, phase=phase, turn=turn, wall_seconds=elapsed,
                           replies=result, cached_tokens=[r.num_cached_tokens for r in replies],
                           mtp=mtp_delta(before, after), sampling_parameters=policy,
                           preemptions=sum(r["metrics"]["num_preemptions"] for r in result))
                all_rows[mode, phase, turn] = row
                write(args.output / f"{mode}.{phase}.{turn}.json", row)
                print(json.dumps({k:v for k,v in row.items() if k != "replies"}), flush=True)
        for phase in ("tuned", "native_after"):
            for turn in range(3):
                a, b = all_rows[mode, "native_before", turn], all_rows[mode, phase, turn]
                comparisons.append(dict(mode=mode, phase=phase, turn=turn,
                    measured_equal_work_ratio=a["wall_seconds"] / b["wall_seconds"],
                    pairs=equality(a["replies"], b["replies"])))
    write(args.output / "comparisons.json", comparisons)
    write(args.output / "actual_activation_audit.json", llm.collective_rpc(
        "fp8_report", args=(str(args.output / "actual_activation_audit"),)))
    write(args.output / "completion.json", dict(completed=True, promoted=False, requests=108,
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS),
        paired_frozen_screen_passed=all(p["passed"] for r in comparisons for p in r["pairs"]),
        scope="Causal fixed-work eager diagnostic, not production CUDA-graph speed or functional task quality."))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
