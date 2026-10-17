"""Separate native scheduling variability from a guarded Mirage model change.

Run through the six-GPU queue. These are reproducibility probes, not a broad
quality evaluation or a replacement for the original performance baseline.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from inference_bench import ROOT, MODELS, chat_prompt, make_prompts, serialize, sha, write
from inference_compare import quality

PROBES = ["Compute 17 * 23. Give the number and explain your calculation.",
          "Write a Python function that returns the first duplicate in a list, or None.",
          "Explain why a mutable default argument in Python can cause a bug and show a fix."]


def worker(args):
    # Keep the same arithmetic kernels; make offline request admission synchronous.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if args.mirage_spec:
        os.environ["GEMMA_MIRAGE_SPEC"] = str(args.mirage_spec.resolve())
        sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    args.output.mkdir(parents=True, exist_ok=False)
    model = ROOT / "models" / MODELS[0]
    config = dict(model=str(model), dtype="bfloat16", kv_cache_dtype="auto",
                  max_model_len=32768, max_num_seqs=6, max_num_batched_tokens=2048,
                  gpu_memory_utilization=.8, language_model_only=True,
                  enable_prefix_caching=False, seed=42, disable_log_stats=False)
    if args.mirage_spec:
        config["worker_cls"] = "benchmarks.training_perf.inference_mirage_worker.MirageWorker"
    if args.profile:
        config["profiler_config"] = dict(profiler="torch", torch_profiler_dir=str(args.output / "traces"),
                                       torch_profiler_with_stack=False)
    write(args.output / "provenance.json", {
        "config": config, "source_sha256": sha(Path(__file__)),
        "model_config_sha256": sha(model / "config.json"),
        "weights": [{"name": p.name, "bytes": p.stat().st_size,
                     "mtime_ns": p.stat().st_mtime_ns} for p in sorted(model.glob("*.safetensors"))],
        "versions": {k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers")},
        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "mirage_spec_sha256": sha(args.mirage_spec) if args.mirage_spec else None})
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompts = [chat_prompt(tokenizer, p) for p in PROBES]
    write(args.output / "prompts.json", prompts)
    llm = LLM(**config)
    params = SamplingParams(temperature=0, max_tokens=128, logprobs=5)
    for repeat in range(2):
        single = [serialize(llm.generate([p], params, use_tqdm=False)[0]) for p in prompts]
        batch = [serialize(r) for r in llm.generate(prompts, params, use_tqdm=False)]
        write(args.output / f"single.{repeat}.json", single)
        write(args.output / f"batch.{repeat}.json", batch)
    if args.profile:
        fixed = make_prompts(tokenizer, 1024, 1)
        params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
        llm.generate(fixed, params, use_tqdm=False)
        llm.start_profile(profile_prefix="short")
        llm.generate(fixed, params, use_tqdm=False)
        llm.stop_profile()
    write(args.output / "completion.json", {"completed": True})


def suite(args):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 6 or any(not u.startswith("GPU-") for u in devices):
        raise ValueError("Reserve GPUs0–5 through the queue")
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = Path(tempfile.mkdtemp(prefix="mir-", dir="/alex/gemma_swe_artifacts"))
    write(args.output / "ipc.json", {"directory": str(ipc)})
    phases = ("stock_before", "mirage", "stock_after") if args.mirage_spec else ("stock_before", "stock_after")
    for phase in phases:
        children = []
        for index, device in enumerate(devices):
            label = f"{phase}/gpu{index}"
            temporary = ipc / phase / str(index)
            temporary.mkdir(parents=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": device,
                   "PYTHONDONTWRITEBYTECODE": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                   "TMPDIR": str(temporary), "VLLM_RPC_BASE_PATH": str(temporary),
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MAX_JOBS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
                   "FLASHINFER_WORKSPACE_BASE": str(args.output / "cache/flashinfer"),
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            if args.mirage_spec:
                runtime = json.loads(args.mirage_spec.read_text())
                env["PATH"] = runtime["cuda_bin"] + os.pathsep + env["PATH"]
            for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                env[key] = str(args.output / "cache" / label / key)
            (args.output / phase).mkdir(exist_ok=True)
            log = (args.output / phase / f"gpu{index}.log").open("w")
            command = [sys.executable, str(Path(__file__).resolve()), "worker",
                       "--output", str(args.output / label)]
            if phase == "mirage":
                command += ["--mirage-spec", str(args.mirage_spec.resolve())]
            if args.profile and index in (0, 2):
                command.append("--profile")
            children.append((subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        while any(child.poll() is None for child, _ in children):
            if any(child.poll() not in (None, 0) for child, _ in children):
                raise RuntimeError("Reproducibility worker failed; preserve partial evidence")
            time.sleep(.2)
        for child, log in children:
            log.close()
            if child.returncode:
                raise RuntimeError("Reproducibility worker failed")
    write(args.output / "comparisons.json", compare_outputs(args.output, phases))
    write(args.output / "completion.json", {"completed": True, "promoted": False,
          "scope": "Fixed offline scheduling, B1 and B3 chat probes; unchanged general quality is not established."})


def compare_outputs(output, phases):
    comparisons = {}
    for index in range(6):
        reference_dir = output / "stock_before" / f"gpu{index}"
        for phase in phases:
            current = output / phase / f"gpu{index}"
            if (reference_dir / "prompts.json").read_bytes() != (current / "prompts.json").read_bytes():
                raise ValueError("Reproducibility prompt mismatch")
            a, b = [json.loads((p / "provenance.json").read_text()) for p in (reference_dir, current)]
            for key in ("weights", "model_config_sha256", "versions", "CUDA_VISIBLE_DEVICES",
                        "VLLM_ENABLE_V1_MULTIPROCESSING"):
                if a[key] != b[key]:
                    raise ValueError(f"Reproducibility provenance mismatch: {key}")
            configs = [dict(p["config"]) for p in (a, b)]
            workers = [c.pop("worker_cls", None) for c in configs]
            expected = "benchmarks.training_perf.inference_mirage_worker.MirageWorker" if phase == "mirage" else None
            profiles = [c.pop("profiler_config", None) for c in configs]
            for profile in profiles:
                if profile is not None:
                    profile.pop("torch_profiler_dir")
            if workers != [None, expected] or configs[0] != configs[1] or profiles[0] != profiles[1]:
                raise ValueError("Reproducibility configuration mismatch")
        for mode in ("single", "batch"):
            def read(phase, repeat):
                return json.loads((output / phase / f"gpu{index}" / f"{mode}.{repeat}.json").read_text())
            reference = read("stock_before", 0)
            for phase in phases:
                for repeat in range(2):
                    comparisons[f"gpu{index}/{mode}/{phase}/{repeat}"] = quality(reference, read(phase, repeat))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("suite", "worker"))
    parser.add_argument("--mirage-spec", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (suite if args.action == "suite" else worker)(args)


if __name__ == "__main__":
    main()
