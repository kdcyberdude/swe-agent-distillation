"""Prepare a local native E2B actor command; caller owns leases/lifetime.

No model imports, GPU contexts or server launches. Updated adapter actors need
the prospective E2B export binding and a real loaded-actor density witness.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "models/gemma-4-E2B-it"
UUIDS = ["GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4", "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445", "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c", "GPU-1738707b-dfa6-96df-839a-a291d4272011"]
CONFIG_SHA = "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(gpu, port):
    if type(gpu) is not int or gpu not in range(6) or type(port) is not int or not 18080 <= port <= 18085:
        raise ValueError("Use admitted physicalGPU0–5 and reserved local actor port18080–18085")
    if sha(BASE / "config.json") != CONFIG_SHA or version("vllm") != "0.30.0" or version("transformers") != "5.17.0":
        raise ValueError("Prospective native actor checkpoint/config/runtime changed")
    checkpoint = BASE / "model.safetensors"
    stat = checkpoint.stat()
    with checkpoint.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 16*2**20:
            raise ValueError("Invalid checkpoint header")
        header_sha = hashlib.sha256(stream.read(size)).hexdigest()
    package = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm"
    sources = [BASE/name for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]]
    sources += [package/name for name in ["model_executor/models/gemma4.py", "model_executor/models/gemma4_mm.py",
        "model_executor/layers/logits_processor.py", "engine/arg_utils.py"]]
    argv = [str(ROOT / "benchmarks/.venv/bin/vllm"), "serve", str(BASE),
        "--served-model-name", "gemma-4-E2B-it", "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--max-model-len", "32768",
        "--language-model-only", "--gpu-memory-utilization", "0.85", "--max-num-seqs", "6",
        "--max-num-batched-tokens", "4096", "--enable-chunked-prefill", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--default-chat-template-kwargs", json.dumps({"enable_thinking": True}),
        "--logprobs-mode", "raw_logprobs", "--enable-lora", "--max-lora-rank", "32"]
    return {"schema": "e2b_native_actor_entry_v1", "status": "prepared_only_not_runtime_qualified",
        "argv": argv, "environment": {"CUDA_VISIBLE_DEVICES": UUIDS[gpu], "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"},
        "physical_gpu": gpu, "endpoint": f"http://127.0.0.1:{port}/v1", "GPU6_excluded": True,
        "source_sha256": {str(path): sha(path) for path in sources},
        "checkpoint_identity": {"path": str(checkpoint), "bytes": stat.st_size,
            "stat": [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns], "header_sha256": header_sha,
            "full_weight_sha256": None},
        "protocol": {"combined_prompt_generation_tokens_max": 32768, "frozen_base_alias": "gemma-4-E2B-it",
            "behavior_density": "Actual captured raw model logprob before temperature/topk/topp; request sampling transforms separately recorded",
            "updated_actor": "Requires distinct alias, prospective E2B export SHA/source binding and real server-loaded adapter/action-density witness"},
        "caller_required": ["Root reconciles quiet queue/live owners and inherited UUID lease; no competing training on selected card",
            "Record bounded server parent/rank cleanup, RAM/VRAM/CPU/time limits and real ready/capture boundaries",
            "Scrub provider credentials from server environment; keep local endpoint only",
            "Qualify actual native selected-action density, masks, sharedKV/PLE/adapters before GRPO update",
            "Collect fresh independent real-reward K6 attempts from prospectively admitted TRAIN tasks; preserve protected TEST/quarantine"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = prepare(args.gpu, args.port)
    with args.output.open("x") as stream:
        json.dump(value, stream, indent=2); stream.write("\n")
    print(json.dumps({"output": str(args.output), "status": value["status"]}))


if __name__ == "__main__":
    main()
