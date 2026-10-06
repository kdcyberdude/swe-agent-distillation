"""Benchmark one model/GPU layout while the focused controllers are stopped."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "benchmarks/.venv/bin/python"
PORT = 8010


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--parallel", type=int, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--memory", type=float, default=0.90)
    parser.add_argument("--label", required=True)
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--pp-layer-partition")
    args = parser.parse_args()
    if len(args.gpus.split(",")) != args.parallel:
        parser.error("GPU count and pipeline parallel size differ")
    for service in ("gemma-swe-5090.service", "gemma-swe-4090.service"):
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", service]).returncode == 0:
            parser.error(f"{service} is active")
    output = (ROOT / "benchmarks/results/serving_tuning" /
              datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") / args.label)
    output.mkdir(parents=True)
    command = [str(PYTHON), str(ROOT / "benchmarks/serve_model.py"), args.model,
               "--port", str(PORT), "--gpus", args.gpus,
               "--parallel", str(args.parallel), "--max-model-len", str(args.context),
               "--gpu-memory-utilization", str(args.memory)]
    if args.language_model_only:
        command.append("--language-model-only")
    if args.pp_layer_partition:
        command += ["--pp-layer-partition", args.pp_layer_partition]
    record = {"model": args.model, "gpus": args.gpus, "parallel": args.parallel,
              "context": args.context, "command": command,
              "started_at": datetime.now(timezone.utc).isoformat()}
    with (output / "server.log").open("w") as log:
        server = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"server exited {server.returncode} during startup")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except Exception:
                pass
            time.sleep(5)
        else:
            raise RuntimeError("server did not become ready within 10 minutes")
        client = subprocess.run(
            [str(PYTHON), str(ROOT / "benchmarks/bench_qwen_serving.py"),
             "--base-url", f"http://127.0.0.1:{PORT}", "--model", args.model,
             "--label", args.label, "--scenarios", "typical", "long", "--output",
             str(output / "result.json")], cwd=ROOT, text=True, capture_output=True,
            timeout=900)
        (output / "client.log").write_text(client.stdout + client.stderr)
        if client.returncode:
            raise RuntimeError(f"benchmark client exited {client.returncode}")
        record["scenarios"] = [{key: value for key, value in row.items() if key != "replies"}
                               for row in json.loads((output / "result.json").read_text())["scenarios"]]
        record["status"] = "complete"
    except Exception as error:
        record["status"] = "error"
        record["error"] = str(error)
        record["server_log_tail"] = (output / "server.log").read_text(errors="replace")[-5000:]
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        (output / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"output": str(output), "status": record["status"],
                      "scenarios": record.get("scenarios"), "error": record.get("error")}))


if __name__ == "__main__":
    main()
