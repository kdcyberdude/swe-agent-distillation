"""Start a locally hosted model for the SWE exploration."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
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
        "directory": "qwen3.8-27b", "gpus": "0,1,2,3,4,6,5",
        "parallel": ["--pipeline-parallel-size", "7"], "context": 262144,
        "tool_parser": "qwen3_xml", "reasoning_parser": "qwen3",
        "chat_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
        "gdn_prefill_backend": "triton",
        "gpu_memory_utilization": 0.90,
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
    "orcasaq-2-27b": {
        "directory": "orcasaq-2-27b", "gpus": "2,3,4,6",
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
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--performance-mode", choices=("balanced", "interactivity", "throughput"))
    parser.add_argument("--optimization-level", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--disable-mtp", action="store_true")
    parser.add_argument("--mtp-tokens", type=int)
    parser.add_argument("--mtp-max-model-len", type=int)
    parser.add_argument("--enable-mfu-metrics", action="store_true")
    parser.add_argument("--gdn-prefill-backend",
                        choices=("auto", "triton", "flashinfer", "cutedsl"))
    parser.add_argument("--pp-layer-partition", help="Comma-separated vLLM pipeline layer counts")
    parser.add_argument("--enable-lora", action="store_true")
    parser.add_argument("--max-lora-rank", type=int, default=16)
    parser.add_argument("--raw-logprobs", action="store_true",
                        help="Explicitly serve model log probabilities before sampling transforms")
    parser.add_argument("--lora-module", action="append", default=[],
                        help="Serve a named adapter as NAME=PATH; may be repeated")
    parser.add_argument("--check-gpus", action="store_true", help="Validate GPU selection without loading the model")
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
    memory_utilization = (args.gpu_memory_utilization if args.gpu_memory_utilization is not None
                          else config.get("gpu_memory_utilization", 0.90))
    argv = [
        str(ROOT / "benchmarks/.venv/bin/vllm"), "serve", str(model_path),
        "--served-model-name", args.model, "--host", "127.0.0.1", "--port", str(args.port),
        *parallel, "--max-model-len", str(args.max_model_len or config["context"]),
        "--gpu-memory-utilization", str(memory_utilization),
        "--max-num-seqs", str(args.max_num_seqs),
        "--enable-prefix-caching", "--enable-auto-tool-choice",
        "--tool-call-parser", config["tool_parser"],
        "--reasoning-parser", config["reasoning_parser"],
    ]
    if chat_kwargs := config.get("chat_kwargs"):
        argv += ["--default-chat-template-kwargs", json.dumps(chat_kwargs)]
    if args.max_num_batched_tokens is not None:
        argv += ["--max-num-batched-tokens", str(args.max_num_batched_tokens)]
    if args.performance_mode is not None:
        argv += ["--performance-mode", args.performance_mode]
    if args.optimization_level is not None:
        argv += ["--optimization-level", str(args.optimization_level)]
    if args.language_model_only:
        argv.append("--language-model-only")
    if args.enable_lora or args.lora_module:
        argv += ["--enable-lora", "--max-lora-rank", str(args.max_lora_rank)]
    if args.lora_module:
        argv += ["--lora-modules", *args.lora_module]
    if args.raw_logprobs:
        argv += ["--logprobs-mode", "raw_logprobs"]
    if args.enable_mfu_metrics:
        argv.append("--enable-mfu-metrics")
    if not args.disable_mtp and (speculative_config := config.get("speculative_config")):
        if args.mtp_tokens is not None:
            speculative_config = {**speculative_config,
                                  "num_speculative_tokens": args.mtp_tokens}
        if args.mtp_max_model_len is not None:
            speculative_config = {**speculative_config,
                                  "max_model_len": args.mtp_max_model_len}
        argv += ["--speculative-config", json.dumps(speculative_config)]
    gdn_prefill_backend = (args.gdn_prefill_backend if args.gdn_prefill_backend is not None
                           else config.get("gdn_prefill_backend"))
    if gdn_prefill_backend and gdn_prefill_backend != "auto":
        argv += ["--gdn-prefill-backend", gdn_prefill_backend]
    if cpu_offload_gb := config.get("cpu_offload_gb"):
        argv += ["--cpu-offload-gb", str(cpu_offload_gb)]
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                "VLLM_API_KEY"):
        env.pop(key, None)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = args.gpus or config["gpus"]
    if args.pp_layer_partition:
        env["VLLM_PP_LAYER_PARTITION"] = args.pp_layer_partition
    output = ROOT / "benchmarks/results" / args.model
    output.mkdir(parents=True, exist_ok=True)
    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid,name,memory.total,driver_version", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    )
    if gpu_info.returncode:
        raise RuntimeError(f"nvidia-smi failed: {gpu_info.stderr}")
    inventory = [line.split(", ") for line in gpu_info.stdout.splitlines()]
    buses = {int(row[0]): int(row[1].split(":")[1], 16) for row in inventory}
    requested = [int(index) for index in env["CUDA_VISIBLE_DEVICES"].split(",")]
    expected = [buses[index] for index in requested]
    probe = subprocess.run(
        [sys.executable, "-c", "import json, torch; print(json.dumps([torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())]))"],
        env=env, text=True, capture_output=True, check=True,
    )
    resolved = json.loads(probe.stdout)
    if resolved != expected:
        raise RuntimeError(f"CUDA GPU selection mismatch: expected PCI buses {expected}, got {resolved}")
    if args.check_gpus:
        print(json.dumps({"gpus": env["CUDA_VISIBLE_DEVICES"], "resolved_pci_bus_ids": resolved}))
        return
    server_config = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "vllm_version": importlib.metadata.version("vllm"),
        "model_path": str(model_path),
        "gpus": env["CUDA_VISIBLE_DEVICES"],
        "pp_layer_partition": env.get("VLLM_PP_LAYER_PARTITION"),
        "cuda_device_order": env["CUDA_DEVICE_ORDER"],
        "resolved_pci_bus_ids": resolved,
        "gpu_inventory": gpu_info.stdout.splitlines(),
        "argv": argv,
    }
    (output / "server_config.json").write_text(json.dumps(server_config, indent=2))
    gpu_label = env["CUDA_VISIBLE_DEVICES"].replace(",", "_")
    (output / f"server_config_gpus_{gpu_label}.json").write_text(json.dumps(server_config, indent=2))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (output / f"server_config_{stamp}_gpus_{gpu_label}.json").write_text(json.dumps(server_config, indent=2))
    print(json.dumps({"argv": argv, "gpus": env["CUDA_VISIBLE_DEVICES"]}), flush=True)
    os.execvpe(argv[0], argv, env)


if __name__ == "__main__":
    main()
