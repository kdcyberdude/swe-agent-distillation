"""Run the cheap native batch-shape screen before full paired E2B generation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from inference_bench import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    directory = Path(__file__).parent
    stages = [("operations", "inference_prefill_batch_probe.py", [], spec["operation_spec"], 600),
              ("generation", "inference_quality.py", ["generate"], spec["quality_spec"], 2400)]
    for name, script, action, runtime, timeout in stages:
        with (args.output / f"{name}.log").open("w") as log:
            subprocess.run([sys.executable, str(directory / script), *action, "--spec", runtime,
                            "--output", str(args.output / name)], stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout, check=True)
    write(args.output / "completion.json", {"completed": True, "promoted": False,
          "scope": "Operation screen then full public reasoning/coding and synthetic context generation; "
                   "separate CPU grading still required. Frozen output screens remain reported."})


if __name__ == "__main__":
    main()
