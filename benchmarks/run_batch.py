"""Resume one locally hosted model across all tasks and selected harnesses."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_one import ROOT


HARNESSES = ["mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi"]


def run_one(model: str, harness: str, instance: str, base_url: str,
            anthropic_url: str, context: int) -> dict:
    cmd = [
        sys.executable, str(ROOT / "benchmarks/run_one.py"), "--model", model,
        "--harness", harness, "--instance", instance, "--base-url", base_url,
        "--anthropic-url", anthropic_url, "--context", str(context),
    ]
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=False)
    output_path = ROOT / "benchmarks/results" / model / harness / instance / "result.json"
    record = json.loads(output_path.read_text()) if output_path.exists() else {}
    return {
        "model": model, "harness": harness, "instance_id": instance,
        "status": record.get("status", "no_result"),
        "resolved": record.get("verification", {}).get("resolved"),
        "exit_code": result.returncode,
        "error": record.get("error", result.stderr[-1000:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--anthropic-url", default="http://127.0.0.1:4000")
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--harnesses", nargs="+", choices=HARNESSES, default=HARNESSES)
    parser.add_argument("--instances", nargs="*")
    args = parser.parse_args()
    instances = args.instances or [
        json.loads(line)["instance_id"] for line in (ROOT / "data/tasks.jsonl").open()
    ]
    jobs = [(args.model, harness, instance, args.base_url, args.anthropic_url, args.context)
            for instance in instances for harness in args.harnesses]
    print(json.dumps({"total_jobs": len(jobs), "workers": args.workers}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, *job) for job in jobs]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
