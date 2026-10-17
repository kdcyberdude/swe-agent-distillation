"""Compare native PP6 with PP3/PP2 on the workstation's RTX 5090s.

Reserve all six comparison GPUs, keep the original global1/6/1 workload and
full-K native QAT operations. No tensor parallelism or model substitution.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from inference_bench import MODELS, write
from inference_compare import compare
from inference_mirage_screen import baseline_ready


def layouts(devices):
    if len(devices) != 6 or len(set(devices)) != 6 or any(not u.startswith("GPU-") for u in devices):
        raise ValueError("Reserve the six explicit comparison GPU UUIDs")
    return [("stock_pp6", devices),
            ("pp3_5090", [devices[i] for i in (0, 1, 5)]),
            ("pp2_5090", devices[:2])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    baseline_ready(Path(spec["baseline_job"]), Path(spec["baseline_audit"]))
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if devices != spec["gpu_uuids"]:
        raise ValueError("GPU ordering differs from the pinned physical0–5 mapping")
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = Path(tempfile.mkdtemp(prefix="mipp-", dir="/alex/gemma_swe_artifacts"))
    write(args.output / "ipc.json", {"directory": str(ipc)})
    for label, assigned in layouts(devices):
        temporary = ipc / label
        temporary.mkdir()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(assigned),
               "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MAX_JOBS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
               "TMPDIR": str(temporary), "VLLM_RPC_BASE_PATH": str(temporary),
               "FLASHINFER_WORKSPACE_BASE": str(args.output / "cache/flashinfer")}
        for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            env[key] = str(args.output / "cache" / label / key)
        command = [sys.executable, str(Path(__file__).with_name("inference_bench.py")),
                   "run", "--model", MODELS[1], "--tp", "1", "--pp", str(len(assigned)),
                   "--output", str(args.output / label)]
        with (args.output / f"{label}.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=450, check=True)
    write(args.output / "comparisons.json", {
        label: compare(args.output / "stock_pp6", args.output / label)
        for label in ("pp3_5090", "pp2_5090")})
    write(args.output / "completion.json", {"completed": True, "promoted": False,
        "scope": "Matched cold-cache performance and frozen output screen. Quality not established."})


if __name__ == "__main__":
    main()
