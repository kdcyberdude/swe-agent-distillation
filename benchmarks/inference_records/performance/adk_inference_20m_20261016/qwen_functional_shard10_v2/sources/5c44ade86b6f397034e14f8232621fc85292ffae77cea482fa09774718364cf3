"""Paired E2B reasoning/coding evaluation; reference answers never enter prompts.

Generation uses an isolated six-GPU queue lease. Grading is a separate CPU job;
generated code runs in disposable resource-limited Docker containers.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from inference_bench import ROOT, MODELS, chat_prompt, serialize, sha, write
from inference_mirage_screen import baseline_ready

PIPELINES = {"pp3_5090": (0, 1, 5), "pp2_5090": (0, 1)}


def label(variant, large, index):
    return (f"{variant}-pp{len(PIPELINES[variant]) if variant in PIPELINES else 6}"
            if large else f"{variant}-gpu{index}")


def datasets(spec):
    result = {}
    for record in spec["datasets"]:
        path = Path(record["path"])
        if sha(path) != record["sha256"]:
            raise ValueError("Evaluation dataset changed")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as source:
            rows = [json.loads(line) for line in source]
        if len(rows) != record["count"]:
            raise ValueError("Incomplete evaluation dataset")
        result[record["name"]] = rows
    return result


def indices(spec, kind, count):
    record = next((r for r in spec.get("datasets", []) if r["name"] == kind), {})
    selected = record.get("indices", list(range(count)))
    if len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < count for i in selected):
        raise ValueError("Invalid evaluation selection")
    return selected


def matched_configurations(a, b, candidate):
    configs = [dict(p["config"]) for p in (a, b)]
    flags = [p.pop("kv_sharing_fast_prefill") for p in configs]
    workers = [p.pop("worker_cls", None) for p in configs]
    if candidate == "tp2_nccl":
        if [(p.pop("tensor_parallel_size"), p.pop("pipeline_parallel_size"),
             p.pop("disable_custom_all_reduce", False)) for p in configs] != [(1, 6, False), (2, 3, True)]:
            raise ValueError("Unmatched quality topology")
    elif candidate in PIPELINES:
        if [(p.pop("tensor_parallel_size"), p.pop("pipeline_parallel_size"),
             p.pop("disable_custom_all_reduce", False)) for p in configs] != [(1, 6, False), (1, len(PIPELINES[candidate]), False)]:
            raise ValueError("Unmatched quality topology")
    elif candidate == "prefill512":
        if [(p.pop("tensor_parallel_size"), p.pop("pipeline_parallel_size"),
             p.pop("disable_custom_all_reduce", False), p.pop("max_num_batched_tokens"))
                for p in configs] != [(1, 6, False, 2048), (1, 6, False, 512)]:
            raise ValueError("Unmatched native prefill configuration")
    expected_worker = {"mirage": "benchmarks.training_perf.inference_mirage_worker.MirageWorker",
        "pp_memory": "inference_gemma_pp_memory.GemmaPipelineMemoryWorker"}.get(candidate)
    if flags != [False, candidate == "fast_prefill"] or workers != [None, expected_worker] or configs[0] != configs[1]:
        raise ValueError("Unmatched quality configurations")


def prompt(kind, row):
    if kind == "retrieval":
        return row["question"]
    if kind == "gsm8k":
        return ("Solve this problem. Explain briefly, then end with #### followed "
                "by the final numeric answer.\n\n" + row["question"])
    return ("Complete the following Python function. Return the complete code, "
            "including the provided definition and any necessary imports. "
            "Do not include Markdown or explanatory prose.\n\n" + row["prompt"])


def numeric_answer(text):
    matches = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if not matches:
        return None
    try:
        return Decimal(matches[-1].replace(",", ""))
    except InvalidOperation:
        return None


def code_answer(text, row):
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = fenced.group(1) if fenced else text
    if not re.search(rf"\bdef\s+{re.escape(row['entry_point'])}\s*\(", code):
        code = row["prompt"] + code
    return code


def worker(args, spec):
    # Fixed offline admission prevents host timing from changing prompt batches.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if args.variant == "mirage":
        os.environ["GEMMA_MIRAGE_SPEC"] = spec["mirage_spec"]
        sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    data = datasets(spec)
    args.output.mkdir(parents=True, exist_ok=False)
    large = spec.get("model", "small") == "large"
    replicas = 1 if large else 6
    if (args.replica >= replicas or large and args.variant == "fast_prefill"
            or not large and args.variant in ("tp2_nccl", "prefill512", "pp_memory", *PIPELINES)):
        raise ValueError("Invalid model/replica/variant combination")
    model = ROOT / "models" / MODELS[int(large)]
    config = dict(model=str(model), dtype="bfloat16", kv_cache_dtype="auto",
                  max_model_len=32768, max_num_seqs=6, max_num_batched_tokens=2048,
                  gpu_memory_utilization=.8, language_model_only=True,
                  enable_prefix_caching=False, seed=42, disable_log_stats=False,
                  tensor_parallel_size=1, pipeline_parallel_size=6 if large else 1,
                  kv_sharing_fast_prefill=args.variant == "fast_prefill")
    if args.variant == "mirage":
        config["worker_cls"] = "benchmarks.training_perf.inference_mirage_worker.MirageWorker"
    if args.variant == "tp2_nccl":
        config.update(tensor_parallel_size=2, pipeline_parallel_size=3, disable_custom_all_reduce=True)
    elif args.variant in PIPELINES:
        config["pipeline_parallel_size"] = len(PIPELINES[args.variant])
    elif args.variant == "prefill512":
        config["max_num_batched_tokens"] = 512
    elif args.variant == "pp_memory":
        config["worker_cls"] = "inference_gemma_pp_memory.GemmaPipelineMemoryWorker"
        os.environ["GEMMA_PP_MEMORY_AUDIT"] = str(args.output / "memory_audit")
    write(args.output / "provenance.json", {
        "config": config, "source_sha256": sha(Path(__file__)),
        "model_config_sha256": sha(model / "config.json"),
        "weights": [{"name": p.name, "bytes": p.stat().st_size,
                     "mtime_ns": p.stat().st_mtime_ns} for p in sorted(model.glob("*.safetensors"))],
        "versions": {k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers")},
        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "mirage_spec_sha256": sha(Path(spec["mirage_spec"])) if args.variant == "mirage" else None,
        "datasets": spec["datasets"]})
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    llm = LLM(**config)
    with (args.output / "requests.jsonl").open("w") as calls, (args.output / "outputs.jsonl").open("w") as replies:
        for kind, rows in data.items():
            selection = [(i, rows[i]) for i in indices(spec, kind, len(rows)) if i % replicas == args.replica]
            batch_size = 1 if kind == "retrieval" else 6
            for start in range(0, len(selection), batch_size):
                batch = selection[start:start + batch_size]
                inputs = [chat_prompt(tokenizer, prompt(kind, row)) for _, row in batch]
                for (index, _), item in zip(batch, inputs):
                    calls.write(json.dumps({"dataset": kind, "index": index, **item}) + "\n")
                calls.flush()
                outputs = llm.generate(inputs, SamplingParams(temperature=0,
                    max_tokens={"gsm8k": 512, "humaneval": 1024, "retrieval": 128}[kind]), use_tqdm=False)
                for (index, _), output in zip(batch, outputs):
                    replies.write(json.dumps({"dataset": kind, "index": index,
                                              **serialize(output)}) + "\n")
                replies.flush()
                print(json.dumps({"dataset": kind, "completed": start + len(batch)}), flush=True)


def generate(args, spec):
    baseline_ready(Path(spec["baseline_job"]), Path(spec["baseline_audit"]))
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 6 or any(not u.startswith("GPU-") for u in devices):
        raise ValueError("Reserve GPUs0–5 through the queue")
    datasets(spec)  # Verify data before CUDA work.
    args.output.mkdir(parents=True, exist_ok=False)
    reuse = spec.get("reuse_stock_generation")
    if reuse:
        source = Path(reuse).resolve()
        expected = spec["reuse_stock_sha256"]
        required = {"completion.json", *(f"stock-pp6/{name}.jsonl" for name in ("requests", "outputs")),
                    "stock-pp6/provenance.json"}
        if (spec.get("model") != "large" or expected.keys() != required
                or any(sha(source / name) != digest for name, digest in expected.items())):
            raise ValueError("Reused stock evidence changed or is incomplete")
        if (json.loads((source / "completion.json").read_text())["generation_complete"] is not True
                or json.loads((source / "stock-pp6/provenance.json").read_text())["datasets"] != spec["datasets"]):
            raise ValueError("Reused stock dataset/generation differs")
        (args.output / "stock-pp6").symlink_to(source / "stock-pp6", target_is_directory=True)
        write(args.output / "stock_reuse.json", {"source": str(source), "sha256": expected,
            "scope": "Original completed stock calls/outputs reused unchanged; paired prompts/configurations verified at grading."})
    ipc = Path(tempfile.mkdtemp(prefix="miq-", dir="/alex/gemma_swe_artifacts"))
    write(args.output / "ipc.json", {"directory": str(ipc)})
    allocation = [devices] if spec.get("model", "small") == "large" else [[u] for u in devices]
    for variant in ("stock", spec.get("candidate", "fast_prefill")):
        if variant == "stock" and reuse:
            continue
        children = []
        for index, assigned in enumerate(allocation):
            if variant in PIPELINES:
                assigned = [devices[i] for i in PIPELINES[variant]]
            name = label(variant, spec.get("model", "small") == "large", index)
            temporary = ipc / name
            temporary.mkdir()
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(assigned),
                   "PYTHONDONTWRITEBYTECODE": "1",
                   "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                   "TMPDIR": str(temporary), "VLLM_RPC_BASE_PATH": str(temporary),
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MAX_JOBS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
                   "FLASHINFER_WORKSPACE_BASE": str(args.output / "cache/flashinfer"),
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
                env[key] = str(args.output / "cache" / name / key)
            log = (args.output / f"{name}.log").open("w")
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--spec", str(args.spec),
                       "--variant", variant, "--replica", str(index), "--output", str(args.output / name)]
            children.append((subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        while any(child.poll() is None for child, _ in children):
            if any(child.poll() not in (None, 0) for child, _ in children):
                raise RuntimeError("Quality worker failed; queue teardown preserves partial calls and outputs")
            time.sleep(.2)
        for child, log in children:
            log.close()
            if child.returncode:
                raise RuntimeError("Quality worker failed")
    write(args.output / "completion.json", {"generation_complete": True, "reused_stock": bool(reuse)})


def sandbox(code, row, image):
    name = "mirage-quality-" + uuid.uuid4().hex
    affinity = sorted(os.sched_getaffinity(0))[:2]
    packages = ROOT / "benchmarks/.venv/lib/python3.12/site-packages"
    command = ["docker", "run", "--rm", "-i", "--name", name, "--network", "none",
        "--log-driver", "none",
        "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534", "--pids-limit", "32", "--memory", "256m",
        "--memory-swap", "256m", "--cpuset-cpus", ",".join(map(str, affinity)),
        "--cpus", "2", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--env", "OMP_NUM_THREADS=1", "--env", "OPENBLAS_NUM_THREADS=1",
        "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--mount", f"type=bind,source={packages / 'numpy'},target=/usr/local/lib/python3.12/site-packages/numpy,readonly",
        "--mount", f"type=bind,source={packages / 'numpy.libs'},target=/usr/local/lib/python3.12/site-packages/numpy.libs,readonly",
        image, "timeout", "--signal=KILL", "4s", "python", "-I", "-B", "-"]
    # Verifier code is sent only to the sandbox, after model generation.
    program = code + "\n" + row["test"] + f"\ncheck({row['entry_point']})\nraise SystemExit(73)\n"
    try:
        result = subprocess.run(command, input=program, text=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
        return result.returncode == 73
    except subprocess.TimeoutExpired:
        return False
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=2)


def grade(args, spec):
    data = datasets(spec)
    source = Path(spec["generation_output"])
    if not json.loads((source / "completion.json").read_text())["generation_complete"]:
        raise ValueError("Incomplete quality generation")
    candidate = spec.get("candidate", "fast_prefill")
    replicas = 1 if spec.get("model", "small") == "large" else 6
    def path(variant, index):
        return source / label(variant, replicas == 1, index)
    for index in range(replicas):
        left, right = (path(v, index) for v in ("stock", candidate))
        if (left / "requests.jsonl").read_bytes() != (right / "requests.jsonl").read_bytes():
            raise ValueError("Unmatched quality prompts")
        a, b = (json.loads((p / "provenance.json").read_text()) for p in (left, right))
        for key in ("weights", "model_config_sha256", "versions",
                    "VLLM_ENABLE_V1_MULTIPROCESSING"):
            if a[key] != b[key]:
                raise ValueError(f"Unmatched quality provenance: {key}")
        devices = a["CUDA_VISIBLE_DEVICES"].split(",")
        expected_devices = [devices[i] for i in PIPELINES[candidate]] if candidate in PIPELINES else devices
        if b["CUDA_VISIBLE_DEVICES"].split(",") != expected_devices:
            raise ValueError("Unmatched quality GPU allocation")
        if a["VLLM_ENABLE_V1_MULTIPROCESSING"] != "0":
            raise ValueError("Paired quality requires fixed offline scheduling")
        matched_configurations(a, b, candidate)
        if candidate == "mirage" and b["mirage_spec_sha256"] != sha(Path(spec["mirage_spec"])):
            raise ValueError("Mirage quality runtime changed")
    args.output.mkdir(parents=True, exist_ok=False)
    def interrupted(*_):
        raise SystemExit("Queue stopped quality grading")
    signal.signal(signal.SIGTERM, interrupted)
    results = {}
    for variant in ("stock", candidate):
        rows = {}
        with (args.output / f"{variant}.jsonl").open("w") as out:
            for index in range(replicas):
                with (path(variant, index) / "outputs.jsonl").open() as file:
                    for line in file:
                        item = json.loads(line)
                        key = (item["dataset"], item["index"])
                        if key in rows:
                            raise ValueError("Duplicate evaluation output")
                        task = data[key[0]][key[1]]
                        if key[0] in ("gsm8k", "retrieval"):
                            answer = numeric_answer(item["text"])
                            passed = answer is not None and answer == numeric_answer(task["answer"])
                        else:
                            passed = sandbox(code_answer(item["text"], task), task, spec["docker_image"])
                        rows[key] = passed
                        out.write(json.dumps({"dataset": key[0], "index": key[1], "passed": passed}) + "\n")
                        out.flush()
        expected = {(kind, i) for kind, items in data.items() for i in indices(spec, kind, len(items))}
        if rows.keys() != expected:
            raise ValueError("Incomplete evaluation outputs")
        results[variant] = rows
    losses = [key for key in results["stock"] if results["stock"][key] and not results[candidate][key]]
    write(args.output / "summary.json", {
        "scores": {variant: {kind: sum(value for (name, _), value in rows.items() if name == kind)
                             for kind in data} for variant, rows in results.items()},
        "counts": {kind: len(indices(spec, kind, len(items))) for kind, items in data.items()},
        "native_correct_candidate_incorrect": losses,
        "paired_no_regression_on_this_corpus": not losses,
        "scope": "Public reasoning/coding cohort only; not a proof of unchanged general quality, "
                 "nor a substitute for the retained numerical and long-context checks."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "worker", "grade"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("stock", "fast_prefill", "mirage", "tp2_nccl", "prefill512", "pp_memory", *PIPELINES))
    parser.add_argument("--replica", type=int, choices=range(6))
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    {"generate": generate, "worker": worker, "grade": grade}[args.action](args, spec)


if __name__ == "__main__":
    main()
