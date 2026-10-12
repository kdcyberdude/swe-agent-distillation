"""Validate and summarize a specific owned deep replay after its natural finish."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results/gpu_setup"
SCRIPTS = Path(__file__).resolve().parent
PYTHON = ["uv", "run", "--no-project", "--python", "/usr/bin/python3"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--before", required=True)
    args = parser.parse_args()
    statepath = RESULTS / "driver615" / (args.label + "-capture-state.json")
    capture = json.loads(statepath.read_text())
    output = RESULTS / args.label
    receipt = output / "deep-completion.json"
    if receipt.exists(): raise FileExistsError(receipt)
    boot = capture["boot_id"]
    assert boot == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    state = {"status": "waiting_for_full_original_gate", "boot_id": boot,
             "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "label": args.label, "before": args.before, "steps": []}

    def save():
        receipt.write_text(json.dumps(state, indent=2) + "\n")

    save()
    try:
        deadline = time.monotonic() + 11000
        while capture["status"] == "running":
            if time.monotonic() >= deadline: raise TimeoutError("Owned replay exceeded capture lifetime")
            assert boot == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            time.sleep(10)
            capture = json.loads(statepath.read_text())
        assert capture["status"] == "complete", "Replay failed; retain raw failure and do not promote a trace"
        commands = [[*PYTHON, "python", str(SCRIPTS / "validate_deep_current.py"), str(output), str(RESULTS / args.before)],
                    [*PYTHON, "--with", "matplotlib", "python", str(SCRIPTS / "summarize_deep_current.py"), str(output)]]
        with (output / "deep-completion.log").open("w") as log:
            for command in commands:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
                state["steps"].append({"command": command, "exit_code": code}); save()
                if code: raise RuntimeError("Deep-profile validation/analysis failed; inspect its retained log")
        state["status"] = "complete"; save()
        print("Actual CURRENT original-exact replay and deep profile completed: " + args.label, flush=True)
    except BaseException as error:
        state.update(status="failed", error=type(error).__name__ + ": " + str(error)); save()
        raise


if __name__ == "__main__":
    main()
