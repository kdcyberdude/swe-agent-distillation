"""Bounded CPU verification; append-only log/receipt and no GPU work."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def rss_group(pgid):
    total = 0
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            line = path.read_text()
            fields = line[line.rfind(")") + 2:].split()
            if int(fields[2]) == pgid and fields[0] != "Z":
                total += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parents[2]
    output = directory / "e2b-grpo-full-cycle-entry-v3.cpu-v1"
    output.mkdir(exist_ok=False)
    os.sched_setaffinity(0, {28, 29})
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2",
                       MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    command = [str(root / "benchmarks/.venv/bin/python"), str(directory / "e2b-grpo-full-cycle-entry-v3.test.py")]
    began, peak, reason = time.monotonic(), 0, "completed"
    with (output / "test.log").open("x") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True)
        while process.poll() is None:
            peak = max(peak, rss_group(process.pid))
            reason = "ram_limit" if peak > 2 * 2**30 else "timeout" if time.monotonic() - began > 120 else "completed"
            if reason != "completed":
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                break
            time.sleep(.05)
        code = process.wait()
    (output / "code").mkdir()
    sources = [Path(__file__).resolve(), directory / "e2b_grpo_native_v3.py", directory / "e2b_grpo_native_v2.py", directory / "e2b_fp32_head_autograd_v1.py", directory / "e2b_stable_selected_logprob_v1.py", directory / "e2b_sampler_distribution_witness_v3.py", directory / "e2b-grpo-full-cycle-entry-v3.py",
               root / "grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py", directory / "e2b-grpo-full-cycle-entry-v3.test.py",
               root / "benchmarks/resum_training.py",
               root / "grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py",
               root / "models/gemma-4-E2B-it/config.json",
               root / "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py"]
    for path in sources:
        (output / "code" / path.name).write_bytes(path.read_bytes())
    report = {"scope": "Tiny synthetic CPU K6/density/mask/objective/update/export/Adam/RNG tests; actual-config LoRA shape fixture only, no full weights/CUDA/services/real tools/real rollouts or quality claim",
              "command": command, "cpu_affinity": [28, 29], "threads": 2,
              "max_rss_bytes": 2 * 2**30, "sampled_peak_rss_bytes": peak,
              "max_wall_seconds": 120, "wall_seconds": time.monotonic() - began,
              "exit_code": code, "reason": reason,
              "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
              "test_log_sha256": hashlib.sha256((output / "test.log").read_bytes()).hexdigest()}
    with (output / "receipt.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report), flush=True)
    raise SystemExit(code if reason == "completed" else 1)


if __name__ == "__main__":
    main()
