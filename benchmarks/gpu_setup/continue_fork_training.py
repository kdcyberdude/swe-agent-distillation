"""Finish the existing fork replay, then run its remaining training controls."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
RESULTS = ROOT / "benchmarks/results/gpu_setup"
STATE = RESULTS / "driver615/patched-training-continuation.json"
PYTHON = ["uv", "run", "--no-project", "--python", "/usr/bin/python3", "python"]
NVML_PYTHON = ["uv", "run", "--no-project", "--python", str(ROOT / "benchmarks/.venv/bin/python"), "python"]
BOOT = "44ca7b94-574f-4f8f-8a5d-3cd0f929c00a"


def save(state):
    STATE.write_text(json.dumps(state, indent=2) + "\n")


def start_ticks(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def execute(script, *args):
    subprocess.run([*PYTHON, str(SCRIPTS / script), *map(str, args)], cwd=ROOT, check=True)


def summarize(label, kind, before):
    directory = RESULTS / label
    if kind == "current":
        execute("summarize_current.py", directory, "--hardware", RESULTS / "patched615_pt",
                "--observation", RESULTS / "stock595_real_model_v3/result.json", "--before", RESULTS / before)
        execute("summarize_current_metrics.py", directory / "hardware-metrics",
                "--before", RESULTS / before / "hardware-metrics")
    else:
        execute("summarize_training.py", directory, "--hardware", RESULTS / "patched615_pt",
                "--before", RESULTS / before)


def main():
    if STATE.exists():
        raise FileExistsError("Continuation already started; inspect its state instead of duplicating it")
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != BOOT:
        raise RuntimeError("The verified fork boot changed")
    execute("verify_arm.py", "--arm", "patched615", "--passthrough", "--output",
            RESULTS / "driver615/patched615-training-continuation-arm.json")
    state = {"boot_id": BOOT, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "status": "waiting_for_existing_default_replay", "jobs": [],
             "recovery_evidence": str(RESULTS / "patched615_pt_current/pcie-collector-recovery.json")}
    save(state)
    try:
        # Attach only to the known processes; never relaunch or stop the existing replay.
        processes = {}
        for pid in (22423, 23044, 24591, 24592):
            ticks = start_ticks(pid)
            if ticks is not None:
                processes[pid] = ticks
        state["attached_process_start_ticks"] = dict(processes)
        save(state)
        deadline = time.monotonic() + 10800
        while processes:
            for pid, ticks in list(processes.items()):
                if start_ticks(pid) != ticks:
                    del processes[pid]
            if time.monotonic() > deadline:
                raise TimeoutError("Existing replay or collector did not finish within its lifetime")
            time.sleep(5)
        directory = RESULTS / "patched615_pt_current"
        result = json.loads((directory / "result.json").read_text())
        if result["closure"]["status"] != "actual_CURRENT_update_naturally_closed" or (directory / "failure.json").exists():
            raise RuntimeError("Existing replay did not close successfully")
        for relative in ("pcie-metrics/receipt.json", "pcie-health/result.json"):
            if json.loads((directory / relative).read_text())["status"] != "stopped_at_preclip":
                raise RuntimeError("Recovered PCIe collector did not complete its accumulation window")
        summarize("patched615_pt_current", "current", "stock615_pt_current")
        state["status"] = "remaining_controls"
        save(state)
        for label, kind, configured, disabled, before in (
            ("patched615_pt_training", "fixed", False, False, "stock615_pt_training"),
            ("patched615_pt_current_sys", "current", True, False, "patched615_pt_current"),
            ("patched615_pt_current_sys_disabled", "current", True, True, "patched615_pt_current_sys"),
            ("patched615_pt_training_sys", "fixed", True, False, "patched615_pt_training"),
        ):
            argv = [*PYTHON, str(SCRIPTS / ("configured_training.py" if configured else "run_training.py"))]
            if configured:
                argv.append(kind)
            argv += ["--label", label]
            if disabled:
                argv.append("--disable-p2p")
            job = {"label": label, "command": argv, "status": "running", "collectors": []}
            state["jobs"].append(job)
            save(state)
            print("Starting " + label, flush=True)
            with (RESULTS / "driver615" / (label + "-orchestration.log")).open("w") as log:
                main_process = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                job["pid"] = main_process.pid
                save(state)
                collectors = []
                if kind == "current":
                    directory = RESULTS / label
                    while not (directory / "parent.receipt.json").exists() and main_process.poll() is None:
                        time.sleep(1)
                    if main_process.poll() is not None:
                        raise RuntimeError("CURRENT exited before collector admission; inspect its log")
                    for script in ("sample_current.py", "sample_pcie_current.py", "sample_pcie_health_current.py"):
                        interpreter = PYTHON if script == "sample_current.py" else NVML_PYTHON
                        command = [*interpreter, str(SCRIPTS / script), str(directory)]
                        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                        collectors.append(process)
                        job["collectors"].append({"command": command, "pid": process.pid})
                        save(state)
                job["exit_code"] = main_process.wait()
                for process, receipt in zip(collectors, job["collectors"]):
                    receipt["exit_code"] = process.wait()
                save(state)
            if job["exit_code"] or any(row["exit_code"] for row in job["collectors"]):
                raise RuntimeError("Training control or collector failed: " + label)
            summarize(label, kind, before)
            job["status"] = "complete"
            save(state)
        state["status"] = "complete"
        save(state)
        print("All fork training controls and their summaries are complete", flush=True)
    except BaseException as error:
        state.update(status="failed", error=type(error).__name__ + ": " + str(error))
        save(state)
        raise


if __name__ == "__main__":
    main()
