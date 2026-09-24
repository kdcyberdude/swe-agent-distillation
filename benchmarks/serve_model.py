"""Start a locally hosted model for the SWE exploration."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct": {
        "directory": "gemma-4-31b-it-qat-w4a16-ct", "gpus": "0,1,5",
        "parallel": ["--pipeline-parallel-size", "3"], "context": 262144,
        "tool_parser": "gemma4", "reasoning_parser": "gemma4",
        "chat_kwargs": {"enable_thinking": True},
    },
    "gemma-4-31b-it": {
        "directory": "gemma-4-31b-it", "gpus": "2,3,4,6",
        "parallel": ["--pipeline-parallel-size", "4"], "context": 262144,
        "tool_parser": "gemma4", "reasoning_parser": "gemma4",
        "chat_kwargs": {"enable_thinking": True},
    },
    "qwen3.8-27b": {
        "directory": "qwen3.8-27b", "gpus": "2,3,4,6",
        "parallel": ["--pipeline-parallel-size", "4"], "context": 262144,
        "tool_parser": "qwen3_xml", "reasoning_parser": "qwen3",
        "chat_kwargs": {"enable_thinking": True},
    },
    "muse-glimmer-30b": {
        "directory": "muse-glimmer-30b", "gpus": "2,3,4,6",
        "parallel": ["--pipeline-parallel-size", "4"], "context": 131072,
        "tool_parser": "muse_glimmer", "reasoning_parser": "muse_glimmer",
    },
    "agentic-27b": {
        "directory": "agentic-27b", "gpus": "2,3,4,6",
        "parallel": ["--pipeline-parallel-size", "4"], "context": 262144,
        "tool_parser": "qwen3_xml", "reasoning_parser": "qwen3",
        "chat_kwargs": {"enable_thinking": True},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpus", help="Override CUDA_VISIBLE_DEVICES")
    parser.add_argument("--parallel", type=int, help="Override the TP or PP degree")
    parser.add_argument("--parallel-mode", choices=["tp", "pp"], help="Override parallel mode")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    args = parser.parse_args()

    config = MODELS[args.model]
    model_path = ROOT / "models" / config["directory"]
    if not (model_path / "config.json").exists():
        parser.error(f"Model is not downloaded: {model_path}")
    parallel = config["parallel"].copy()
    if args.parallel_mode:
        parallel[0] = "--tensor-parallel-size" if args.parallel_mode == "tp" else "--pipeline-parallel-size"
    if args.parallel:
        parallel[1] = str(args.parallel)
    argv = [
        str(ROOT / "benchmarks/.venv/bin/vllm"), "serve", str(model_path),
        "--served-model-name", args.model, "--host", "127.0.0.1", "--port", str(args.port),
        *parallel, "--max-model-len", str(args.max_model_len or config["context"]),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--max-num-seqs", "8",
        "--enable-prefix-caching", "--enable-auto-tool-choice",
        "--tool-call-parser", config["tool_parser"],
        "--reasoning-parser", config["reasoning_parser"],
    ]
    if chat_kwargs := config.get("chat_kwargs"):
        argv += ["--default-chat-template-kwargs", json.dumps(chat_kwargs)]
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                "VLLM_API_KEY"):
        env.pop(key, None)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = args.gpus or config["gpus"]
    output = ROOT / "benchmarks/results" / args.model
    output.mkdir(parents=True, exist_ok=True)
    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    )
    (output / "server_config.json").write_text(json.dumps({
        "started_at": datetime.now(timezone.utc).isoformat(),
        "vllm_version": importlib.metadata.version("vllm"),
        "model_path": str(model_path),
        "gpus": env["CUDA_VISIBLE_DEVICES"],
        "gpu_inventory": gpu_info.stdout.splitlines(),
        "argv": argv,
    }, indent=2))
    print(json.dumps({"argv": argv, "gpus": env["CUDA_VISIBLE_DEVICES"]}), flush=True)
    os.execvpe(argv[0], argv, env)


if __name__ == "__main__":
    main()
