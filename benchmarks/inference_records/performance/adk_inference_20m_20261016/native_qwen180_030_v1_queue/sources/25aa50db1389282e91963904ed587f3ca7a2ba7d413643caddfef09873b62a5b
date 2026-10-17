"""Stock Qwen3.8 FP8/MTP4/xhigh baseline; bounded six-GPU queue only."""
from __future__ import annotations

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

from inference_bench import ROOT, SCENARIOS, serialize, sha, summarize, write
from inference_qwen_prepare import validate_config


CHAT_TEMPLATE_KWARGS = dict(enable_thinking=True, reasoning_effort="xhigh", preserve_thinking=True)


def validate_reasoning(spec):
    contract = json.loads(Path(spec["qualification_contract"]).read_text())
    if contract["fixed"]["chat_template"] != CHAT_TEMPLATE_KWARGS:
        raise ValueError("Use the current xhigh reasoning contract; retain medium results separately")


def reasoning_prompt(tokenizer, content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True,
        add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS, return_dict=False)


def performance_prompts(tokenizer, length, count):
    marker = "UNIQUE_QWEN_CONTENT_MARKER_20261015"
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}], tokenize=False,
        add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS)
    if template.count(marker) != 1:
        raise ValueError("Cannot preserve the complete xhigh-reasoning template")
    before, after = template.split(marker)
    prefix, suffix = [tokenizer.encode(s, add_special_tokens=False) for s in (before, after)]
    tasks = [json.loads(line) for line in (ROOT / "data/tasks.jsonl").read_text().splitlines()]
    corpus = "\n".join(row["problem_statement"] for row in tasks[:24])
    result = []
    for index in range(count):
        content = tokenizer.encode(
            f"Request {index}. Review these software issues and explain a concrete fix.\n" + corpus,
            add_special_tokens=False)
        budget = length - len(prefix) - len(suffix)
        if budget <= 0 or not content:
            raise ValueError("Prompt budget must preserve the chat template")
        body = (content * (budget // len(content) + 1))[:budget]
        result.append({"prompt_token_ids": prefix + body + suffix})
    return result


def mtp_delta(before, after):
    names = ("vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens",
             "vllm:spec_decode_num_drafts")
    def scalar(rows, name):
        return sum(row["value"] for row in rows if row["name"] == name)
    result = {name: scalar(after, name) - scalar(before, name) for name in names}
    drafted, accepted = (result[name] for name in names[:2])
    if drafted <= 0 or not 0 <= accepted <= drafted:
        raise ValueError("MTP must actually draft tokens with valid acceptance counters")
    positions = [r["values"] for r in after
                 if r["name"] == "vllm:spec_decode_num_accepted_tokens_per_pos"]
    if not positions or any(len(row) != 4 for row in positions):
        raise ValueError("MTP counters must expose all four configured draft positions")
    result["accepted_fraction"] = accepted / drafted
    return result


def engine_config(spec, tp, pp):
    chunk = spec.get("prefill_chunk_tokens", 2048)
    if type(chunk) is not int or chunk not in (512, 2048, 8192):
        raise ValueError("Use a declared native prefill chunk setting")
    config = dict(model=spec["model"], dtype="bfloat16", kv_cache_dtype="auto",
        tensor_parallel_size=tp, pipeline_parallel_size=pp,
        max_model_len=32768, max_num_seqs=6, max_num_batched_tokens=chunk,
        gpu_memory_utilization=.8, enable_prefix_caching=False, seed=42,
        disable_log_stats=False, language_model_only=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 4})
    backend = spec.get("fp8_linear_backend", "auto")
    if backend not in ("auto", "triton"):
        raise ValueError("This comparison supports only native auto or Triton block FP8")
    if backend == "triton":
        config["kernel_config"] = {"linear_backend_per_quant": {"fp8_block_w8a8": backend}}
    gdn_backend = spec.get("gdn_prefill_backend", "auto")
    if gdn_backend not in ("auto", "triton"):
        raise ValueError("This comparison supports only native auto or Triton GDN prefill")
    if gdn_backend == "triton":
        config["additional_config"] = {"gdn_prefill_backend": gdn_backend}
    if spec.get("adaptive_prefill", False):
        if chunk != 2048:
            raise ValueError("Adaptive admission preserves stock model buffers")
        config["scheduler_cls"] = "inference_scheduler.AdaptivePrefillScheduler"
    if tp > 1:
        config["disable_custom_all_reduce"] = True
    return config


def worker(args, spec):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    model = Path(spec["model"])
    for key in ("prepare_completion", "qualification_contract"):
        if sha(Path(spec[key])) != spec[f"{key}_sha256"]:
            raise ValueError(f"Pinned Qwen prerequisite changed: {key}")
    validate_reasoning(spec)
    prepare = json.loads(Path(spec["prepare_completion"]).read_text())
    if not prepare["verified"] or prepare["revision"] != spec["revision"]:
        raise ValueError("Verify the pinned official checkpoint before GPU admission")
    validate_config(json.loads((model / "config.json").read_text()))
    args.output.mkdir(parents=True, exist_ok=False)
    config = engine_config(spec, args.tp, args.pp)
    if args.profile_only:
        config["profiler_config"] = dict(profiler="torch", torch_profiler_dir=str(args.output / "traces"),
                                       torch_profiler_with_stack=False)
    if spec.get("adaptive_prefill", False):
        os.environ["GEMMA_PREFILL_SCHEDULER_AUDIT"] = str(args.output / "scheduler_audit.jsonl")
    provenance = {"config": config,
        "repo": prepare["repo"], "revision": spec["revision"],
        "weights": [r for r in prepare["files"] if r["name"].endswith(".safetensors")],
        "model_config_sha256": sha(model / "config.json"),
        "source_sha256": sha(Path(__file__)),
        "versions": {k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers", "triton")},
        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
        "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
        "scope": "Original official FP8/MTP weights; BF16 KV; 32K common comparison; text only."}
    write(args.output / "engine_configuration.json", provenance)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    llm = LLM(**config)
    if args.profile_only:
        fixed = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
        llm.generate(performance_prompts(tokenizer, 512, 1), fixed, use_tqdm=False)
        for name, length in (("short", 1024), ("long", 31488)):
            prompts = performance_prompts(tokenizer, length, 1)
            write(args.output / f"{name}.prompts.json", prompts)
            llm.start_profile(profile_prefix=name)
            replies = llm.generate(prompts, fixed, use_tqdm=False)
            llm.stop_profile()
            write(args.output / f"{name}.outputs.json", [serialize(r) for r in replies])
        write(args.output / "profile_complete.json", {"completed": True,
            "scope": "Separate instrumented target/MTP traces, not throughput or functional quality evidence."})
        return
    questions = ["Compute 17 * 23. Give the number and explain your calculation.",
                 "Write a Python function that returns the first duplicate in a list, or None.",
                 "Explain why a mutable default argument in Python can cause a bug and show a fix."]
    for mode, sampling in (("greedy", {"temperature": 0, "seed": 42}),
                           ("sampled", {"temperature": 1., "top_p": .95, "top_k": 20,
                                        "min_p": 0., "presence_penalty": 0.,
                                        "repetition_penalty": 1., "seed": 42})):
        output = args.output if mode == "greedy" else args.output / mode
        output.mkdir(exist_ok=True)
        write(output / "provenance.json", {**provenance, "sampling_parameters": sampling})
        fixed = SamplingParams(**sampling, max_tokens=128, min_tokens=128, ignore_eos=True)
        llm.generate(performance_prompts(tokenizer, 512, 1), fixed, use_tqdm=False)
        for name, length, count, generated in SCENARIOS:
            prompts = performance_prompts(tokenizer, length, count)
            write(output / f"{name}.prompts.json", prompts)
            llm.generate(prompts, fixed, use_tqdm=False)
            for repeat in range(3):
                before = [asdict(m) for m in llm.get_metrics()]
                began = time.monotonic()
                outputs = llm.generate(prompts, fixed, use_tqdm=False)
                elapsed = time.monotonic() - began
                after = [asdict(m) for m in llm.get_metrics()]
                replies = [serialize(o) for o in outputs]
                row = {"scenario": name, "repeat": repeat, "prompt_tokens": length,
                    "concurrency": count, "requested_output_tokens": generated,
                    "started_monotonic": began, "finished_monotonic": began + elapsed,
                    **summarize(replies, elapsed), "replies": replies,
                    "mtp": mtp_delta(before, after)}
                write(output / f"{name}.{repeat}.json", row)
                write(output / f"{name}.{repeat}.metrics.json", {"before": before, "after": after})
                print(json.dumps({"mode": mode, **{k: v for k, v in row.items() if k != "replies"}}), flush=True)
        prompts = [{"prompt_token_ids": reasoning_prompt(tokenizer, question)} for question in questions]
        write(output / "quality.prompts.json", prompts)
        replies = llm.generate(prompts, SamplingParams(**sampling, max_tokens=8192, logprobs=5), use_tqdm=False)
        write(output / "quality.json", [serialize(o) for o in replies])
    write(args.output / "measurements_complete.json", {"timing_samples": 18, "quality_probes": 6,
        "quality_cap": 8192, "thinking_effort": CHAT_TEMPLATE_KWARGS["reasoning_effort"], "mtp_k": 4})


def suite(args, spec):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if devices != spec["gpu_uuids"]:
        raise ValueError("Reserve the pinned physical0–5 comparison GPU mapping")
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = Path(tempfile.mkdtemp(prefix="q38-", dir="/alex/gemma_swe_artifacts"))
    env = {**os.environ, "TMPDIR": str(ipc), "VLLM_RPC_BASE_PATH": str(ipc),
           "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MAX_JOBS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
           "FLASHINFER_WORKSPACE_BASE": str(args.output / "cache/flashinfer")}
    for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        env[key] = str(args.output / "cache" / key)
    write(args.output / "ipc.json", {"directory": str(ipc)})
    command = [sys.executable, str(Path(__file__).resolve()), "worker", "--spec", str(args.spec),
               "--tp", str(args.tp), "--pp", str(args.pp), "--output", str(args.output / "model")]
    if args.profile_only:
        command.append("--profile-only")
    with (args.output / "model.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=1200, check=True)
    write(args.output / "completion.json", {"completed": True, "mtp_k": 4,
        "reasoning_effort": CHAT_TEMPLATE_KWARGS["reasoning_effort"],
        "profile_only": args.profile_only,
        "promoted": False, "scope": "Stock baseline and diagnostic output screen only."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("suite", "worker"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=6)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    {"suite": suite, "worker": worker}[args.action](args, json.loads(args.spec.read_text()))


if __name__ == "__main__":
    main()
