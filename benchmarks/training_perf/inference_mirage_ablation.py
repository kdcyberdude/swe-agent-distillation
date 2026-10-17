"""Isolate activation-copy overhead with matched native controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from inference_bench import write
from inference_compare import compare
from inference_mirage_screen import baseline_ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    baseline_ready(Path(spec["baseline_job"]), Path(spec["baseline_audit"]))
    runtimes = [json.loads(Path(spec[key]).read_text()) for key in ("copies_off", "copies_on")]
    flags = [r.pop("audit_inputs") for r in runtimes]
    if flags != [False, True] or runtimes[0] != runtimes[1]:
        raise ValueError("Only activation-copy instrumentation may differ")
    args.output.mkdir(parents=True, exist_ok=False)
    entry = Path(__file__).with_name("inference_bench.py")
    for name, runtime in (("native_before", None), ("copies_off", spec["copies_off"]),
                          ("copies_on", spec["copies_on"]), ("native_after", None)):
        command = [sys.executable, str(entry), "suite", "--models", "small",
                   "--output", str(args.output / name)]
        if runtime:
            command += ["--mirage-spec", runtime]
        with (args.output / f"{name}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           timeout=300, check=True)
    pairs = [(name, "native_before") for name in ("copies_off", "copies_on", "native_after")]
    pairs.append(("copies_off", "copies_on"))
    write(args.output / "comparisons.json", {
        f"{candidate}_vs_{reference}": {
            f"small-gpu{i}": compare(args.output / reference / f"small-gpu{i}",
                                     args.output / candidate / f"small-gpu{i}")
            for i in range(6)} for candidate, reference in pairs})
    write(args.output / "completion.json", {"completed": True, "promoted": False,
        "scope": "Input-copy performance ablation. Copies-off has no fresh activation audit; "
                 "copies-on retains actual activation checks. Quality remains separate."})


if __name__ == "__main__":
    main()
