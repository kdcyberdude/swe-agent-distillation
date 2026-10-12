"""Compile pinned STREAM source and calibrate host-memory bandwidth."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

from run import ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Fresh directory containing the official stream.c")
    args = parser.parse_args()
    output = args.directory.resolve()
    source = output / "stream.c"
    binary = output / "stream"
    if binary.exists() or (output / "result.json").exists():
        raise FileExistsError("Retain previous host-memory attempts; use a fresh directory")
    command = ["gcc", "-O3", "-march=native", "-mcmodel=medium", "-fopenmp", "-DSTREAM_ARRAY_SIZE=134217728", "-DNTIMES=20",
               str(source), "-o", str(binary)]
    rows = []
    with (output.parent / "benchmark.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        started = datetime.now(timezone.utc).isoformat()
        subprocess.run(command, check=True, timeout=60)
        for threads in (4, 24, 48):
            for repeat in range(3):
                env = os.environ.copy()
                env.update(OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="spread", OMP_PLACES="cores", OMP_DYNAMIC="false")
                log = subprocess.check_output([str(binary)], env=env, text=True, timeout=120)
                (output / f"threads{threads}-r{repeat}.log").write_text(log)
                if "Solution Validates" not in log:
                    raise RuntimeError("STREAM validation failed")
                kernels = re.findall(r"^(Copy|Scale|Add|Triad):\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", log, re.MULTILINE)
                if len(kernels) != 4:
                    raise ValueError("Missing STREAM kernel metrics")
                rows.extend({"threads": threads, "repeat": repeat, "kernel": kernel,
                             "best_logical_gb_s": float(rate) / 1000,
                             "average_seconds": float(average), "minimum_seconds": float(minimum), "maximum_seconds": float(maximum)}
                            for kernel, rate, average, minimum, maximum in kernels)
        result = {"source_url": "https://www.cs.virginia.edu/stream/FTP/Code/stream.c", "source_sha256": sha(source),
                  "binary_sha256": sha(binary), "runner_sha256": sha(Path(__file__)), "compile_command": command,
                  "compiler": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                  "array_bytes": 1073741824, "total_array_bytes": 3221225472, "rows": rows,
                  "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "Official STREAM vector kernels, logical read/write traffic; CPU-only calibration",
                  "limitations": ["Workload-specific reference, not a universal host DMA ceiling",
                                  "Logical STREAM traffic omits write-allocation and other physical DRAM traffic",
                                  "Do not equate CPU read/write kernel GB/s with one-way PCIe DMA GB/s",
                                  "Configured memory speed and DIMM population require the separate DMI capture"]}
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Host-memory calibration", "", result["scope"], "",
             "Three 1 GiB arrays exceed the CPU's combined last-level cache. Each result is the median of three "
             "independent runs' best measured bandwidth across 19 post-warmup iterations.", "",
             "| Threads | Copy GB/s | Scale GB/s | Add GB/s | Triad GB/s |", "|---:|---:|---:|---:|---:|"]
    for threads in (4, 24, 48):
        rates = [statistics.median(row["best_logical_gb_s"] for row in rows if row["threads"] == threads and row["kernel"] == kernel)
                 for kernel in ("Copy", "Scale", "Add", "Triad")]
        lines.append("| " + str(threads) + " | " + " | ".join(f"{rate:.2f}" for rate in rates) + " |")
    lines += ["", *[f"- {note}" for note in result["limitations"]], "",
              "[STREAM definitions and run rules](https://www.cs.virginia.edu/stream/ref.html)", ""]
    (output / "summary.md").write_text("\n".join(lines))
    print(f"Wrote {output / 'summary.md'}")


if __name__ == "__main__":
    main()
