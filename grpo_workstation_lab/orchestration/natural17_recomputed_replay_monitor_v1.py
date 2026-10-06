"""Original control loop with new entry-source and nested-factory receipts."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
sys.path.insert(0, str(LAB / "adapters"))
import natural17_recomputed_replay_v1 as candidate
import natural17_chunked_replay_monitor_v1 as old

prior = old.prior
OUT, UNIT = candidate.OUT, candidate.UNIT
PLAN = OUT / "external_controls_plan.json"
ENTRY_SOURCE_NAMES = (
    "grpo_workstation_lab/orchestration/natural17_recomputed_replay_exec_v1.py",
    "grpo_workstation_lab/adapters/natural17_recomputed_replay_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_replay_binding_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py",
)


def clone(function):
    value = FunctionType(function.__code__, globals(), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


check_plan = clone(old.check_plan)
_checked_chunked_scores = clone(old.checked_chunked_scores)


def returned_owner(ns, manifest, plan, current=None):
    out = ns["OUT"]
    launch_path, lease_path = out / "launch.json", out / "lease_invocation.json"
    launch, outer = json.loads(launch_path.read_text()), json.loads(lease_path.read_text())
    match = re.fullmatch(r"Running as unit: " + re.escape(UNIT) +
                        r"; invocation ID: ([0-9a-f]{32})\n", launch.get("stderr", ""))
    snapshot = launch.get("source_sha256", {})
    if (launch.get("returncode") != 0 or launch.get("stdout") != "" or match is None or
            launch.get("argv") != ns["systemd_command"](manifest) or
            any(snapshot.get(name) != manifest["code_sha256"][name] for name in ENTRY_SOURCE_NAMES) or
            snapshot.get(str(candidate.MANIFEST.relative_to(ROOT))) != candidate.replay.file_sha(candidate.MANIFEST) or
            outer.get("returncode") != 0 or outer.get("argv") != plan["gpu_lease_command"]):
        raise RuntimeError("Returned launcher/source/outer lease identity unresolved")
    lease = json.loads(outer["stdout"].strip())
    pid = int(lease["main_pid_at_launch"])
    if (lease.get("id") != candidate.RUN_ID or lease.get("unit") != UNIT or
            lease.get("gpu_uuids") != candidate.replay.UUIDS or lease.get("artifact_root") != str(out) or
            lease.get("timeout_seconds") != 900 or pid <= 1):
        raise RuntimeError("Returned lease differs from recomputed replay")
    row = ns["properties"]() if current is None else current
    invocation, cgroup = match.group(1), row.get("ControlGroup", "")
    if (row.get("ActiveState") != "active" or row.get("InvocationID") != invocation or
            row.get("MainPID") != str(pid) or UNIT not in Path(cgroup).parts):
        raise RuntimeError("Returned invocation differs from current same-name unit")
    start_path, starts = out / "main_start.json", []
    for attempt in range(20):
        if start_path.is_file():
            starts = ns["unit_start_events"]()
            if len(starts) == 1 and starts[0].get("__CURSOR"):
                break
        if attempt < 19:
            ns["time"].sleep(.25)
            observed = ns["properties"]()
            if any(observed.get(key) != row.get(key) for key in
                   ("ActiveState", "InvocationID", "MainPID", "ControlGroup")):
                raise RuntimeError("Original invocation changed while awaiting start proof")
    if not start_path.is_file():
        raise RuntimeError("Exact main-process start receipt unavailable")
    start = json.loads(start_path.read_text())
    if (start.get("invocation_id") != invocation or start.get("main_pid") != pid or
            type(start.get("main_pid_start_ticks")) is not int or start["main_pid_start_ticks"] <= 0 or
            cgroup not in start.get("cgroup_text", "") or
            start.get("manifest_sha256") != candidate.replay.file_sha(candidate.MANIFEST) or
            len(starts) != 1 or not starts[0].get("__CURSOR")):
        raise RuntimeError("Original main-process/journal start proof differs")
    for name, expected in manifest["code_sha256"].items():
        path = out / "runtime_code_snapshot" / name
        if not path.is_file() or candidate.replay.file_sha(path) != expected:
            raise RuntimeError("Complete runtime source snapshot missing or changed")
    return {"unit": UNIT, "invocation_id": invocation, "main_pid": pid,
            "control_group": cgroup, "unit_start_cursor": starts[0]["__CURSOR"],
            "main_pid_start_ticks": start["main_pid_start_ticks"],
            "main_start_sha256": candidate.replay.file_sha(start_path),
            "launch_sha256": candidate.replay.file_sha(launch_path),
            "lease_invocation_sha256": candidate.replay.file_sha(lease_path),
            "manifest_sha256": candidate.replay.file_sha(candidate.MANIFEST)}


def checked_chunked_scores(ns, report, rank, owner, binding, frozen):
    _checked_chunked_scores(ns, report, rank, owner, binding, frozen)
    for label in candidate.LABELS:
        saved = json.loads((ns["OUT"] / f"chunked_rank_{rank}_{label}.json").read_text())
        if (saved.get("nested_checkpoint_module_counts") != {"q": 60, "v": 50, "q_norm": 60, "mlp": 60} or
                saved.get("checkpoint_scoring_mode") != "no_grad; nested backward not exercised"):
            raise RuntimeError("Actual nested checkpoint selection or scope receipt differs")


monitor_namespace = clone(old.monitor_namespace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        plan, _ = check_plan()
        print(json.dumps({"dry_run": True, "unit": UNIT, "manifest_sha256": plan["manifest_sha256"]}))
    else:
        monitor_namespace()["run"]()
