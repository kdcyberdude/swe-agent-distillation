"""Resume one locally hosted model across all tasks and selected harnesses."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_one import ROOT, summarize_telemetry
from retain_inference import retain_episode


HARNESSES = ["mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi"]


def run_one(model: str, harness: str, instance: str, base_url: str,
            anthropic_url: str, context: int, timeout_seconds: int | None = None,
            server_config: Path | None = None) -> dict:
    cmd = [
        sys.executable, str(ROOT / "benchmarks/run_one.py"), "--model", model,
        "--harness", harness, "--instance", instance, "--base-url", base_url,
        "--anthropic-url", anthropic_url, "--context", str(context),
    ]
    if server_config is not None:
        cmd += ["--server-config", str(server_config)]
    process = subprocess.Popen(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True)
    try:
        _, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
        cleanup_containers(ROOT / "benchmarks/results" / model / harness / instance)
        output_path = ROOT / "benchmarks/results" / model / harness / instance / "result.json"
        try:
            record = json.loads(output_path.read_text())
        except (OSError, json.JSONDecodeError):
            record = {"model": model, "harness": harness, "instance_id": instance}
        telemetry = summarize_telemetry(output_path.parent / "llm_requests.jsonl")
        if telemetry:
            record["model_call_telemetry"] = telemetry
        record.update(status="timeout", elapsed_seconds=timeout_seconds,
                      episode_timeout_seconds=timeout_seconds,
                      finished_at=datetime.now(timezone.utc).isoformat(),
                      error=f"Episode exceeded {timeout_seconds} seconds")
        output_path.write_text(json.dumps(record, indent=2))
        retain_episode(output_path.parent)
        return {"model": model, "harness": harness, "instance_id": instance,
                "status": "timeout", "resolved": False, "exit_code": None,
                "error": record["error"]}
    output_path = ROOT / "benchmarks/results" / model / harness / instance / "result.json"
    record = json.loads(output_path.read_text()) if output_path.exists() else {}
    if timeout_seconds is not None:
        record["episode_timeout_seconds"] = timeout_seconds
        output_path.write_text(json.dumps(record, indent=2))
    retain_episode(output_path.parent)
    return {
        "model": model, "harness": harness, "instance_id": instance,
        "status": record.get("status", "no_result"),
        "resolved": record.get("verification", {}).get("resolved"),
        "exit_code": process.returncode,
        "error": record.get("error", stderr[-1000:]),
    }


def cleanup_containers(run_dir: Path) -> None:
    listing = subprocess.run(["docker", "ps", "-q", "--filter", "ancestor=gemma-swe-sandbox:public"],
                             capture_output=True, text=True)
    if not listing.stdout.strip():
        return
    details = subprocess.run(["docker", "inspect", *listing.stdout.split()],
                             capture_output=True, text=True)
    if details.returncode:
        return
    for container in json.loads(details.stdout):
        if any(mount.get("Type") == "bind" and mount.get("Destination") == "/workspace"
               and Path(mount["Source"]).is_relative_to(run_dir)
               for mount in container.get("Mounts", [])):
            subprocess.run(["docker", "rm", "-f", container["Id"]], capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--anthropic-url", default="http://127.0.0.1:4000")
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--harnesses", nargs="+", choices=HARNESSES, default=HARNESSES)
    parser.add_argument("--instances", nargs="*")
    parser.add_argument("--jobs-json", help="Exact JSON list of [harness, instance] pairs")
    parser.add_argument("--timeout-seconds", type=int,
                        help="Maximum wall time for one task, including setup and verification")
    parser.add_argument("--server-config", type=Path,
                        help="Archived configuration of the server handling these episodes")
    args = parser.parse_args()
    instances = args.instances or [
        json.loads(line)["instance_id"] for line in (ROOT / "data/tasks.jsonl").open()
    ]
    pairs = json.loads(args.jobs_json) if args.jobs_json else [
        (harness, instance) for instance in instances for harness in args.harnesses]
    jobs = [(args.model, harness, instance, args.base_url, args.anthropic_url, args.context,
             args.timeout_seconds, args.server_config) for harness, instance in pairs]
    print(json.dumps({"total_jobs": len(jobs), "workers": args.workers}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, *job) for job in jobs]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
