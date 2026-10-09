"""Small matched E2B SFT matrix: 4090, 5090 and six GPUs, eager versus SDPA."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "benchmarks/.venv/bin/python"


def main():
    failures = []
    for hardware, selection in [("4090", "2"), ("5090", "0"), ("six", "0,1,2,3,4,5")]:
        labels = []
        for attention in ["eager", "sdpa"]:
            label = f"e2b_{hardware}_{attention}_gpu_v2_r3"
            labels.append(label)
            worker = [str(PYTHON)]
            if hardware == "six":
                worker += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=6"]
            worker += [str(ROOT / "benchmarks/training_perf/sft.py"), "--model", "e2b",
                "--inputs", str(ROOT / "benchmarks/results/training_perf/inputs/sft_e2b.json"),
                "--output", "{output}", "--attention", attention, "--activation-storage", "gpu", "--repeats", "3"]
            command = [str(PYTHON), str(ROOT / "benchmarks/training_perf/run.py"), "--label", label,
                       "--gpus", selection, "--timeout", "900", "--", *worker]
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode:
                failures.append(label)
        if not any(label in failures for label in labels):
            subprocess.run([str(PYTHON), str(ROOT / "benchmarks/training_perf/compare.py"),
                *[str(ROOT / "benchmarks/results/training_perf" / label) for label in labels]], check=True)
    print(json.dumps({"failures": failures}), flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
