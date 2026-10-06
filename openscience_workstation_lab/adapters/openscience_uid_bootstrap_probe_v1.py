"""Bounded CPU/Docker bootstrap check; no model request or verifier execution."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import run_one_openscience_v11 as native

ROOT = native.ROOT
OUT = native.LAB / "experiments/OPENSCIENCEUIDBOOTSTRAP1"
MANIFEST = native.LAB / "configs/openscience_uid_bootstrap_probe_v1.json"
UNIT = "grpo-lab-openscienceuidbootstrap1.service"


def write(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    manifest = json.loads(MANIFEST.read_text())
    for path, expected in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Probe source changed: {path}")
    shown = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "MainPID", "-p", "InvocationID"],
                           capture_output=True, text=True, check=True)
    identity = dict(line.split("=", 1) for line in shown.stdout.splitlines() if "=" in line)
    if identity["MainPID"] != str(os.getpid()) or identity["InvocationID"] != os.environ.get("INVOCATION_ID"):
        raise RuntimeError("Original probe unit identity differs")
    until = time.monotonic() + 10
    while True:
        state = json.loads((ROOT / "grpo_workstation_lab/orchestration/state.json").read_text())
        leases = [row for row in state["active_lab_jobs"] if row["id"] == manifest["id"]]
        if leases:
            break
        if time.monotonic() >= until:
            raise RuntimeError("Probe lease was not committed")
        time.sleep(0.1)
    if len(leases) != 1 or leases[0]["unit"] != UNIT or leases[0]["gpu_uuids"]:
        raise RuntimeError("Exact zero-GPU CPU/Docker lease required")
    native.source_gate()
    task = native.base.frozen_task(native.INSTANCE)
    harness = native.base.harness_module()
    started = time.monotonic()
    marker = uuid.uuid4().hex
    name = f"openscience-uid-bootstrap-{os.getpid()}-{marker[:12]}"
    result = {"status": "running", "identity": identity, "task_number": 9,
              "instance_id": native.INSTANCE, "model_requests": 0, "verifier_calls": 0,
              "name": name, "marker": marker, "cleanup": {}}
    write("original_start.json", {**result, "pid": os.getpid(),
        "start_ticks": int(Path(f"/proc/{os.getpid()}/stat").read_text().rpartition(")")[2].split()[19])})
    def expired(*_):
        raise TimeoutError("300-second bootstrap probe deadline exceeded")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 300)
    attempted = confirmed = False
    try:
        for path in (OUT / "private/relay", OUT / "private/config", OUT / "private/cache"):
            path.mkdir(parents=True)
        workspace = harness.start_workspace(task, OUT)
        workspace.chmod(0o700)
        argv = native.container_command(OUT, name, marker)
        write("actor_launch_intent.json", {"argv": argv, "name": name, "marker": marker})
        attempted = True
        returned = native.proven.checked(argv, timeout=25)
        result["actor_returned_id"] = returned
        owned = native.inspect_owned(name, marker, OUT)
        if owned is None or owned[0] != returned:
            raise RuntimeError("Original bootstrap actor ownership differs")
        confirmed = True
        result["actor_container_id"], result["actor_inspect"] = owned
        harness.bootstrap(returned, task["repo"], OUT / "sandbox_setup.log", created_at=task["created_at"])
        result["post_bootstrap_head"] = native.proven.checked(
            ["docker", "exec", "-w", "/workspace", returned, "git", "rev-parse", "HEAD"])
        result["status"] = "bootstrap_passed"
    except Exception as error:
        result.update(status="bootstrap_failed", error_type=type(error).__name__, error=str(error))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if attempted:
            native.reconcile_attempt(OUT, result, name, marker, launch_confirmed=confirmed)
        else:
            result["cleanup"]["actor_not_launched"] = True
        result["elapsed_seconds"] = time.monotonic() - started
        write("result.json", result)
    return 0 if result["status"] == "bootstrap_passed" else 1


if __name__ == "__main__":
    sys.exit(main())
