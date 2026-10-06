"""Run isolated BF16 Qwen serving comparisons after focused runs are paused."""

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
RESULTS = ROOT / "benchmarks/results/serving_tuning"
PORT = 8010
SIX = "0,1,2,3,4,5"
SEVEN = "0,1,2,3,4,6,5"
TRIALS = {
    "7_mtp": (SEVEN, 7, []),
    "7_mtp_text": (SEVEN, 7, ["--language-model-only"]),
    "7_mtp_text_batch8k": (SEVEN, 7, ["--language-model-only",
                                        "--max-num-batched-tokens", "8192"]),
    "7_mtp_text_auto_gdn": (SEVEN, 7, ["--language-model-only",
                                        "--gdn-prefill-backend", "auto"]),
    "7_mtp_text_balanced": (SEVEN, 7, ["--language-model-only",
                                        "--pp-layer-partition", "14,14,7,7,7,7,8"]),
    "7_plain_text_balanced": (SEVEN, 7, ["--disable-mtp", "--language-model-only",
                                          "--pp-layer-partition", "14,14,7,7,7,7,8"]),
    "7_plain_text_balanced_auto_gdn": (SEVEN, 7, ["--disable-mtp",
                                                   "--language-model-only",
                                                   "--pp-layer-partition", "14,14,7,7,7,7,8",
                                                   "--gdn-prefill-backend", "auto"]),
    "7_plain_text_balanced_o3": (SEVEN, 7, ["--disable-mtp",
                                             "--language-model-only",
                                             "--pp-layer-partition", "14,14,7,7,7,7,8",
                                             "--optimization-level", "3"]),
    "7_mtp_text_throughput": (SEVEN, 7, ["--language-model-only",
                                           "--performance-mode", "throughput"]),
    "7_plain": (SEVEN, 7, ["--disable-mtp"]),
    "7_plain_text": (SEVEN, 7, ["--disable-mtp", "--language-model-only"]),
    "7_plain_text_auto_gdn": (SEVEN, 7, ["--disable-mtp", "--language-model-only",
                                          "--gdn-prefill-backend", "auto"]),
    "6_plain": (SIX, 6, ["--disable-mtp"]),
    "6_plain_text": (SIX, 6, ["--disable-mtp", "--language-model-only"]),
    "6_plain_text_balanced": (SIX, 6, ["--disable-mtp", "--language-model-only",
                                        "--pp-layer-partition", "15,15,9,9,8,8"]),
    "6_plain_text_balanced_auto_gdn": (SIX, 6, ["--disable-mtp",
                                                   "--language-model-only",
                                                   "--pp-layer-partition", "15,15,9,9,8,8",
                                                   "--gdn-prefill-backend", "auto"]),
    "6_plain_text_balanced_o3": (SIX, 6, ["--disable-mtp",
                                             "--language-model-only",
                                             "--pp-layer-partition", "15,15,9,9,8,8",
                                             "--optimization-level", "3"]),
    "6_mtp_text": (SIX, 6, ["--language-model-only"]),
    "6_mtp_text_balanced": (SIX, 6, ["--language-model-only",
                                      "--pp-layer-partition", "15,15,9,9,8,8"]),
    "6_mtp1_text": (SIX, 6, ["--language-model-only", "--mtp-tokens", "1"]),
    "6_mtp2_text": (SIX, 6, ["--language-model-only", "--mtp-tokens", "2"]),
    "6_mtp_text_short_draft": (SIX, 6, ["--language-model-only",
                                            "--mtp-max-model-len", "16384"]),
    "5_plain_text": ("0,1,2,3,5", 5, ["--disable-mtp", "--language-model-only"]),
    "5_mtp_text": ("0,1,2,3,5", 5, ["--language-model-only"]),
    "4_plain_text": ("0,1,2,5", 4, ["--disable-mtp", "--language-model-only"]),
    "4_mtp_text": ("0,1,2,5", 4, ["--language-model-only"]),
    "6_plain_text_batch8k": (SIX, 6, ["--disable-mtp", "--language-model-only",
                                     "--max-num-batched-tokens", "8192"]),
    "6_plain_text_throughput": (SIX, 6, ["--disable-mtp", "--language-model-only",
                                        "--max-num-batched-tokens", "8192",
                                        "--performance-mode", "throughput"]),
    "6_plain_text_throughput_12seq": (SIX, 6, ["--disable-mtp", "--language-model-only",
                                              "--max-num-batched-tokens", "8192",
                                              "--performance-mode", "throughput",
                                              "--max-num-seqs", "12"]),
    "6_plain_text_o3": (SIX, 6, ["--disable-mtp", "--language-model-only",
                                   "--optimization-level", "3"]),
}


def ready() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def wait_gpu_free() -> None:
    for _ in range(120):
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                                 "--format=csv,noheader,nounits"], text=True,
                                capture_output=True, check=True)
        used = {int(row.split(",")[0]): int(row.split(",")[1])
                for row in result.stdout.splitlines()}
        if all(used[index] < 6000 for index in range(7)):
            return
        time.sleep(5)
    raise RuntimeError("GPUs did not release memory before the next trial")


def run_trial(label: str, directory: Path) -> dict:
    gpus, parallel, options = TRIALS[label]
    trial_dir = directory / label
    trial_dir.mkdir(parents=True, exist_ok=True)
    command = [str(PYTHON), str(ROOT / "benchmarks/serve_model.py"), "qwen3.8-27b",
               "--port", str(PORT), "--gpus", gpus, "--parallel", str(parallel),
               "--max-model-len", "262144", "--gpu-memory-utilization", "0.90", *options]
    record = {"label": label, "gpus": gpus, "parallel": parallel, "options": options,
              "started_at": datetime.now(timezone.utc).isoformat()}
    wait_gpu_free()
    with (trial_dir / "server.log").open("w") as output:
        server = subprocess.Popen(command, cwd=ROOT, stdout=output,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"server exited {server.returncode} during startup")
            if ready():
                break
            time.sleep(5)
        else:
            raise RuntimeError("server did not become ready within 10 minutes")
        client = subprocess.run([str(PYTHON), str(ROOT / "benchmarks/bench_qwen_serving.py"),
                                 "--base-url", f"http://127.0.0.1:{PORT}", "--label", label,
                                 "--output", str(trial_dir / "result.json")], cwd=ROOT,
                                text=True, capture_output=True, timeout=1800)
        (trial_dir / "client.log").write_text(client.stdout + client.stderr)
        if client.returncode:
            raise RuntimeError(f"benchmark client exited {client.returncode}")
        record["scenarios"] = [{key: value for key, value in scenario.items()
                                if key != "replies"}
                               for scenario in json.loads((trial_dir / "result.json").read_text())["scenarios"]]
        if label == "7_mtp_text":
            replay = subprocess.run([str(PYTHON), str(ROOT / "benchmarks/bench_qwen_replay.py"),
                                     "--base-url", f"http://127.0.0.1:{PORT}",
                                     "--output", str(trial_dir / "replay.json")], cwd=ROOT,
                                    text=True, capture_output=True, timeout=1800)
            (trial_dir / "replay.log").write_text(replay.stdout + replay.stderr)
            if replay.returncode:
                raise RuntimeError(f"replay client exited {replay.returncode}")
            record["replay"] = json.loads((trial_dir / "replay.json").read_text())
        if label in {"7_mtp_text_batch8k", "6_plain_text_balanced",
                     "7_plain_text_balanced", "6_mtp_text_balanced"}:
            endurance = subprocess.run([str(PYTHON),
                                        str(ROOT / "benchmarks/bench_qwen_endurance.py"),
                                        "--base-url", f"http://127.0.0.1:{PORT}",
                                        "--output", str(trial_dir / "endurance.json")], cwd=ROOT,
                                       text=True, capture_output=True, timeout=1800)
            (trial_dir / "endurance.log").write_text(endurance.stdout + endurance.stderr)
            if endurance.returncode:
                raise RuntimeError(f"endurance client exited {endurance.returncode}")
            record["endurance"] = json.loads((trial_dir / "endurance.json").read_text())
        record["status"] = "complete"
    except Exception as error:
        record["status"] = "error"
        record["error"] = str(error)
        record["server_log_tail"] = (trial_dir / "server.log").read_text(errors="replace")[-5000:]
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        (trial_dir / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", nargs="+", choices=TRIALS, default=list(TRIALS))
    args = parser.parse_args()
    for service in ("gemma-swe-5090.service", "gemma-swe-4090.service"):
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", service]).returncode == 0:
            parser.error(f"{service} is still active")
    directory = RESULTS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory.mkdir(parents=True)
    summaries = []
    for label in args.labels:
        print(f"Starting {label}", flush=True)
        summaries.append(run_trial(label, directory))
        (directory / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        print(json.dumps({"label": label, "status": summaries[-1]["status"],
                          "scenarios": summaries[-1].get("scenarios"),
                          "error": summaries[-1].get("error")}), flush=True)
    print(f"Results: {directory}", flush=True)


if __name__ == "__main__":
    main()
