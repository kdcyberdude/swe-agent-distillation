"""Run one process-scoped SYS replay with its three existing sideband collectors."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from continue_fork_training import PYTHON, NVML_PYTHON, ROOT, RESULTS, SCRIPTS, execute, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--before", required=True)
    parser.add_argument("--disable-p2p", action="store_true")
    args = parser.parse_args()
    if not args.label.replace("_", "").replace("-", "").isalnum():
        parser.error("Use a simple create-only label")
    statepath = RESULTS / "driver615" / (args.label + "-capture-state.json")
    if statepath.exists():
        raise FileExistsError("Capture already started; inspect its recorded processes")
    execute("verify_arm.py", "--arm", "patched615", "--passthrough", "--output",
            RESULTS / "driver615" / (args.label + "-arm.json"))
    directory = RESULTS / args.label
    command = [*PYTHON, str(SCRIPTS / "configured_training.py"), "current", "--label", args.label]
    if args.disable_p2p:
        command.append("--disable-p2p")
    state = {"boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
             "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "command": command, "status": "running", "collectors": [], "comparison_before": args.before}

    def save():
        statepath.write_text(json.dumps(state, indent=2) + "\n")

    save()
    try:
        with (statepath.parent / (args.label + "-capture.log")).open("w") as log:
            main_process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            state["pid"] = main_process.pid
            save()
            while not (directory / "parent.receipt.json").exists() and main_process.poll() is None:
                time.sleep(1)
            if main_process.poll() is not None:
                raise RuntimeError("CURRENT exited before collector admission; inspect its log")
            collectors = []
            for script in ("sample_current.py", "sample_pcie_current.py", "sample_pcie_health_current.py"):
                interpreter = PYTHON if script == "sample_current.py" else NVML_PYTHON
                argv = [*interpreter, str(SCRIPTS / script), str(directory)]
                process = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                collectors.append(process)
                state["collectors"].append({"command": argv, "pid": process.pid})
                save()
            state["exit_code"] = main_process.wait()
            for process, receipt in zip(collectors, state["collectors"]):
                receipt["exit_code"] = process.wait()
            save()
        if state["exit_code"] or any(row["exit_code"] for row in state["collectors"]):
            raise RuntimeError("CURRENT or a sideband collector failed; inspect retained logs")
        summarize(args.label, "current", args.before)
        state["status"] = "complete"
        save()
        print("CURRENT and all three collectors completed: " + args.label, flush=True)
    except BaseException as error:
        state.update(status="failed", error=type(error).__name__ + ": " + str(error))
        save()
        raise


if __name__ == "__main__":
    main()
