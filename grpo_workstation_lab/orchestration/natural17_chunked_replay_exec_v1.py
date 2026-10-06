"""Exact source snapshot and main-process receipts for the new replay."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import natural17_chunked_replay_v1 as candidate
import qat_chunked_replay_binding_v2 as binding
import qat_chunked_activations_policy_v1 as activations
import qat_chunked_qv_policy_v1 as projections
import gemma_tiled_efficient_training_v1 as attention
from lease_run import systemd_command


def write_once(path, row):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(row, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def self_identity(manifest):
    pid, invocation = os.getpid(), os.environ.get("INVOCATION_ID", "")
    ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
    cgroup = Path(f"/proc/{pid}/cgroup").read_text()
    candidate.base.require(re.fullmatch(r"[0-9a-f]{32}", invocation) and ticks > 0 and
                           candidate.UNIT in cgroup, "Exact main-process identity missing")
    deadline = time.monotonic() + 10
    while True:
        state = json.loads((candidate.LAB / "orchestration/state.json").read_text())
        leases = [row for row in state["active_lab_jobs"] if row["id"] == candidate.RUN_ID]
        if leases or time.monotonic() >= deadline:
            break
        time.sleep(.1)
    candidate.base.require(len(leases) == 1 and leases[0]["unit"] == candidate.UNIT and
                           leases[0]["main_pid_at_launch"] == str(pid) and
                           leases[0]["gpu_uuids"] == candidate.replay.UUIDS and
                           leases[0]["artifact_root"] == str(candidate.OUT), "Exact main-process lease missing")
    shown = subprocess.run(["systemctl", "--user", "show", candidate.UNIT, "-p", "ActiveState",
                            "-p", "MainPID", "-p", "InvocationID", "-p", "ControlGroup"],
                           capture_output=True, text=True, check=True, timeout=8)
    fields = dict(line.split("=", 1) for line in shown.stdout.splitlines())
    candidate.base.require(fields.get("ActiveState") == "active" and fields.get("MainPID") == str(pid) and
                           fields.get("InvocationID") == invocation and
                           candidate.UNIT in Path(fields.get("ControlGroup", "")).parts and
                           fields["ControlGroup"] in cgroup, "Original live main-process unit differs")
    launch = json.loads((candidate.OUT / "launch.json").read_text())
    match = re.fullmatch(r"Running as unit: " + re.escape(candidate.UNIT) +
                         r"; invocation ID: ([0-9a-f]{32})\n", launch.get("stderr", ""))
    candidate.base.require(launch.get("returncode") == 0 and launch.get("stdout") == "" and
                           launch.get("argv") == systemd_command(manifest) and match and match.group(1) == invocation and
                           launch["source_sha256"].get(str(candidate.MANIFEST.relative_to(ROOT))) ==
                           candidate.replay.file_sha(candidate.MANIFEST), "Original launch snapshot differs")
    return {"invocation_id": invocation, "main_pid": pid, "main_pid_start_ticks": ticks,
            "cgroup_text": cgroup, "start_monotonic_ns": time.monotonic_ns(),
            "manifest_sha256": candidate.replay.file_sha(candidate.MANIFEST)}


def snapshot_sources(manifest):
    directory = candidate.OUT / "runtime_code_snapshot"
    directory.mkdir()
    for name, expected in manifest["code_sha256"].items():
        data = (ROOT / name).read_bytes()
        candidate.base.require(candidate.replay.digest(data) == expected, "Source changed while snapshotting")
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        path.chmod(0o400)


def main():
    manifest = json.loads(candidate.MANIFEST.read_text())
    candidate.validate_for_execution(manifest)
    candidate.base.require(binding.prior.chunked_rotary is activations.chunked_rotary and
                           binding.prior.ChunkedLoRA is projections.ChunkedLoRA and
                           binding.prior.register_training_backend is attention.register_training_backend and
                           projections.TOKEN_CHUNK == attention.QUERY_CHUNK == 1024,
                           "Imported factory bindings differ")
    identity = self_identity(manifest)
    snapshot_sources(manifest)
    write_once(candidate.OUT / "main_start.json", identity)
    code = subprocess.run(manifest["learner_command"], check=False).returncode
    write_once(candidate.OUT / "main_exit.json", {**identity, "returncode": code,
               "exit_monotonic_ns": time.monotonic_ns()})
    return code


if __name__ == "__main__":
    sys.exit(main())
