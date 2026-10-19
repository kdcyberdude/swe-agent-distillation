"""Bounded native Qwen layout/chunk comparisons with stock and a fresh control."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from inference_bench import sha, write
from inference_compare import compare
from inference_pipeline_screen import layouts


def matched_policy(left, right, topology="pp3_5090"):
    for key in ("repo", "revision", "weights", "model_config_sha256", "versions",
                "chat_template_kwargs", "sampling_parameters"):
        if left[key] != right[key]:
            raise ValueError(f"Qwen policy/provenance differs: {key}")
    configs = [dict(p["config"]) for p in (left, right)]
    parallel = []
    for config in configs:
        if config["speculative_config"] != {"method": "mtp", "num_speculative_tokens": 4}:
            raise ValueError("Keep native MTP k=4 verification")
        parallel.append((config.pop("tensor_parallel_size"), config.pop("pipeline_parallel_size"),
                         config.pop("disable_custom_all_reduce", False)))
    expected = {"pp3_5090": (1, 3, False), "tp2_nccl": (2, 3, True),
                "prefill512": (1, 6, False), "stock_after": (1, 6, False)}
    if parallel != [(1, 6, False), expected[topology]]:
        raise ValueError("Unmatched Qwen parallel configuration")
    if topology == "prefill512":
        if [p.pop("max_num_batched_tokens") for p in configs] != [2048, 512]:
            raise ValueError("Keep the declared native prefill chunk pair")
    if configs[0] != configs[1]:
        raise ValueError("Qwen precision, kernels or unrelated settings differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    audit = Path(spec["baseline_audit"])
    if sha(audit) != spec["baseline_audit_sha256"]:
        raise ValueError("Completed Qwen baseline audit changed")
    baseline_job = Path(spec["baseline_job"])
    for row in json.loads(audit.read_text())["audited_files"]:
        if sha(baseline_job / row["path"]) != row["sha256"]:
            raise ValueError("Audited baseline evidence changed")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    runtime = json.loads(Path(spec["qwen_spec"]).read_text())
    if devices != runtime["gpu_uuids"]:
        raise ValueError("Reserve physical0–5 in their pinned UUID order")
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = Path(tempfile.mkdtemp(prefix="qpp-", dir="/alex/gemma_swe_artifacts"))
    write(args.output / "ipc.json", {"directory": str(ipc)})
    candidate = spec.get("candidate", "pp3_5090")
    if candidate not in ("pp3_5090", "tp2_nccl", "prefill512"):
        raise ValueError("Unknown bounded Qwen layout")
    selected = ({"tp2_nccl": [("tp2_nccl", devices, 2, 3)],
                 "pp3_5090": [(*layouts(devices)[1], 1, 3)],
                 "prefill512": [("prefill512", devices, 1, 6)]}[candidate]
                + [("stock_after", devices, 1, 6)])
    for label, assigned, tp, pp in selected:
        temporary = ipc / label
        temporary.mkdir()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(assigned),
            "TMPDIR": str(temporary), "VLLM_RPC_BASE_PATH": str(temporary),
            "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MAX_JOBS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "FLASHINFER_WORKSPACE_BASE": str(args.output / "cache/flashinfer")}
        for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            env[key] = str(args.output / "cache" / label / key)
        qwen_spec = spec["qwen_spec_candidate"] if label == "prefill512" else spec["qwen_spec"]
        command = [sys.executable, str(Path(__file__).with_name("inference_qwen.py")),
            "worker", "--spec", qwen_spec, "--tp", str(tp), "--pp", str(pp),
            "--output", str(args.output / label)]
        with (args.output / f"{label}.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=800, check=True)
    results = {}
    for label, _, _, _ in selected:
        results[label] = {}
        for mode in ("greedy", "sampled"):
            suffix = "sampled" if mode == "sampled" else ""
            left, right = baseline_job / "worker/model" / suffix, args.output / label / suffix
            matched_policy(*(json.loads((p / "provenance.json").read_text()) for p in (left, right)),
                           topology=label)
            results[label][mode] = compare(left, right,
                prefill_chunks=(2048, 512) if label == "prefill512" else None)
    write(args.output / "comparisons.json", results)
    write(args.output / "completion.json", {"completed": True, "promoted": False,
        "scope": "Matched native topology timings and frozen output screens; full quality remains separate."})


if __name__ == "__main__":
    main()
