"""Expose the local vLLM model through Anthropic Messages for Claude Code."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--vllm-url", required=True, help="Local vLLM URL ending in /v1")
    parser.add_argument("--port", type=int, default=4000)
    args = parser.parse_args()
    executable = ROOT / "benchmarks/proxy-env/bin/litellm"
    argv = [str(executable), "--host", "127.0.0.1", "--port", str(args.port),
            "--model", f"hosted_vllm/{args.model}", "--alias", args.model,
            "--api_base", args.vllm_url, "--request_timeout", "86400", "--drop_params"]
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                "VLLM_API_KEY"):
        env.pop(key, None)
    print("Starting local Anthropic-compatible proxy:", args.model, args.port, flush=True)
    os.execvpe(argv[0], argv, env)


if __name__ == "__main__":
    main()
