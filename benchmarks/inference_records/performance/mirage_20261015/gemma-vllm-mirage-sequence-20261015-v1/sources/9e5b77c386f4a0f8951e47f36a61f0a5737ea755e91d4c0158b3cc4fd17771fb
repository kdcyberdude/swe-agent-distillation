"""Keep the remaining controlled inference comparisons in one bounded lease."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from inference_bench import sha, write
from inference_compare import compare
from inference_mirage_screen import baseline_ready
from inference_mirage_select import select_tiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    baseline_ready(Path(spec["baseline_job"]), Path(spec["baseline_audit"]))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    directory = Path(__file__).parent
    python = sys.executable

    def run(name, command, timeout):
        with (output / f"{name}.log").open("w") as log:
            subprocess.run(command + ["--output", str(output / name)], check=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=timeout)

    cores = ",".join(map(str, sorted(os.sched_getaffinity(0))[:2]))
    run("tuning", ["taskset", "-c", cores, python, str(directory / "mirage_projection_tune.py"),
                   "--spec", spec["runtime_spec"]], 900)
    run("native_before", [python, str(directory / "inference_bench.py"), "suite"], 600)

    # A cold-weight gain alone permits model testing, never promotion.
    reports = json.loads((output / "tuning/results.json").read_text())
    selections = [select_tiles(reports, target) for target in (120, 89)]
    small = any(any(shape[0] == 1536 or shape[1] == 1536 for shape in choice)
                for choice in selections)
    large = (5376, 262144) in selections[0]  # PP6's output head is on GPU5/5090.
    model_candidates = []
    if small or large:
        runtime = json.loads(Path(spec["runtime_spec"]).read_text())
        runtime.update(tuning_results=str(output / "tuning/results.json"),
                       tuning_completion=str(output / "tuning/completion.json"),
                       tuning_results_sha256=sha(output / "tuning/results.json"))
        path = output / "model_runtime.json"
        write(path, runtime)
        models = "both" if small and large else "small" if small else "large"
        run("mirage", [python, str(directory / "inference_bench.py"), "suite",
                       "--models", models, "--mirage-spec", str(path)], 900)
        model_candidates = ([f"small-gpu{i}" for i in range(6)] if small else []) + (["large-pp6"] if large else [])
    else:
        write(output / "mirage.skipped.json", {"reason": "No tile passed the frozen numerical gate with >=1.1x cold-operation speed"})
    run("weighted_pp", [python, str(directory / "inference_weighted_pp.py")], 600)
    run("tp2_nccl", [python, str(directory / "inference_bench.py"), "suite",
                     "--models", "large", "--large-tp", "2", "--disable-custom-all-reduce"], 600)
    run("native_after", [python, str(directory / "inference_bench.py"), "suite"], 600)
    comparisons = {}
    pairs = [(f"mirage/{case}", case) for case in model_candidates]
    pairs += [("weighted_pp/large-pp6", "large-pp6"), ("tp2_nccl/large-tp2-pp3", "large-pp6")]
    pairs += [(f"native_after/{case}", case) for case in [f"small-gpu{i}" for i in range(6)] + ["large-pp6"]]
    for candidate, reference in pairs:
        comparisons[candidate] = compare(output / "native_before" / reference, output / candidate)
    write(output / "comparisons.json", comparisons)
    write(output / "completion.json", {"comparisons_complete": True, "promoted": False,
        "scope": "Timing, actual-activation numerics and retained output screens. Broader quality remains required for arithmetic changes."})


if __name__ == "__main__":
    main()
