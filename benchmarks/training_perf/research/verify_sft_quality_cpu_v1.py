"""Run each preparation/test command within two CPU cores/2GiB/120s."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def group_rss(pgid):
    total = 0
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            line = path.read_text(); fields = line[line.rfind(")") + 2:].split()
            if int(fields[2]) == pgid and fields[0] != "Z":
                total += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
        except FileNotFoundError:
            pass
    return total


def main():
    research = Path(__file__).resolve().parent
    root = research.parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=research / "sft-quality-cpu-verification-v1")
    parser.add_argument("--tests-only", action="store_true")
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=False)
    os.sched_setaffinity(0, {28, 29})
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1")
    receipts = []
    commands = ("test_sft_quality_nll_v1.py",) if args.tests_only else ("prepare_sft_quality_inputs_v1.py", "test_sft_quality_nll_v1.py")
    for name in commands:
        command = [str(root / "benchmarks/.venv/bin/python"), str(research / name)]
        started, peak, reason = time.monotonic(), 0, "completed"
        path = output / (name + ".log")
        with path.open("x") as stream:
            process = subprocess.Popen(command, env=environment, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                peak = max(peak, group_rss(process.pid))
                reason = "RAM_limit" if peak > 2 * 2**30 else "timeout" if time.monotonic() - started > 120 else "completed"
                if reason != "completed":
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                    break
                time.sleep(.05)
            code = process.wait()
        receipts.append({"command": command, "exit_code": code, "reason": reason,
            "wall_seconds": time.monotonic() - started, "sampled_peak_rss_bytes": peak,
            "log": str(path), "log_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        if code or reason != "completed":
            break
    sources = [research / name for name in ("prepare_sft_quality_inputs_v1.py", "sft_quality_nll_v1.py",
        "test_sft_quality_nll_v1.py", "verify_sft_quality_cpu_v1.py", "sft-quality-milestone-plan-v1.json")]
    sources += [root / "benchmarks/resum_training.py", root / "benchmarks/training_perf/prepare_varying.py"]
    report = {"CPU_affinity": [28, 29], "threads": 2, "max_RSS_bytes": 2 * 2**30,
        "max_command_seconds": 120, "CUDA_VISIBLE_DEVICES": "", "commands": receipts,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "scope": "Tokenizers and CPU tensor stubs only; no full weights or real policy/evaluation/CUDA/optimizer campaign"}
    with (output / "receipt.json").open("x") as stream:
        json.dump(report, stream, indent=2); stream.write("\n")
    print(json.dumps(report), flush=True)
    raise SystemExit(1 if receipts[-1]["exit_code"] or receipts[-1]["reason"] != "completed" else 0)


if __name__ == "__main__":
    main()
