"""Bounded exact-owned safety monitor for NATURAL17 six-rank replay."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/NATURAL17BF16FALSEV1"
UNIT = "grpo-lab-natural17bf16falsev1.service"
PLAN = OUT / "external_controls_plan.json"
sys.path.insert(0, str(LAB / "adapters"))
import natural17_bf16_false_v1 as candidate  # noqa: E402
sys.path.insert(0, str(LAB / "orchestration"))
from sample_resource import sample  # noqa: E402
from lease_run import systemd_command  # noqa: E402

RETURNED_UNIT = re.compile(
    r"\ARunning as unit: grpo-lab-natural17bf16falsev1\.service; "
    r"invocation ID: ([0-9a-f]{32})\n\Z")


def properties() -> dict:
    row = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState",
                          "-p", "InvocationID", "-p", "ControlGroup", "-p", "MainPID",
                          "-p", "MemorySwapCurrent", "-p", "Result",
                          "-p", "ExecMainStatus"], capture_output=True, text=True,
                         check=True, timeout=8)
    return dict(line.split("=", 1) for line in row.stdout.splitlines() if "=" in line)


def unit_start_events() -> list[dict]:
    """Read manager start records for this unique, single-use transient unit."""
    result = subprocess.run(["journalctl", "--user", "-u", UNIT,
                             "-o", "json", "--no-pager"], capture_output=True,
                            text=True, check=True, timeout=15)
    events = []
    for line in result.stdout.splitlines():
        record = json.loads(line)
        if (record.get("MESSAGE_ID") == "39f53479d3a045ac8e11786248231fbf"
                and record.get("MESSAGE", "").startswith(f"Started {UNIT} ")):
            events.append(record)
    return events


def original_process_or_cgroup_alive(owner: dict) -> bool:
    stat_path = Path(f"/proc/{owner['main_pid']}/stat")
    try:
        ticks = int(stat_path.read_text().rpartition(")")[2].split()[19])
        if ticks == owner["main_pid_start_ticks"]:
            return True
    except (FileNotFoundError, IndexError, ValueError):
        pass
    cgroup = Path("/sys/fs/cgroup") / owner["control_group"].lstrip("/")
    if cgroup.exists():
        try:
            folders = (cgroup, *(path for path in cgroup.rglob("*") if path.is_dir()))
            return any((folder / "cgroup.procs").read_text().strip() for folder in folders)
        except OSError:
            return True
    return False


def check_plan() -> tuple[dict, dict]:
    plan = json.loads(PLAN.read_text())
    manifest = json.loads(candidate.MANIFEST.read_text())
    if (plan.get("schema_version") != 1 or plan.get("unit") != UNIT
            or plan.get("manifest_sha256") != candidate.replay.file_sha(candidate.MANIFEST)
            or plan.get("monitor_sha256") != candidate.replay.file_sha(Path(__file__))
            or plan.get("sample_source_sha256") !=
                candidate.replay.file_sha(LAB / "orchestration/sample_resource.py")
            or plan.get("lease_source_sha256") !=
                candidate.replay.file_sha(LAB / "orchestration/lease_run.py")
            or plan.get("hard_cap_seconds") != 900
            or plan.get("load_no_progress_seconds") != 600
            or plan.get("forward_no_progress_seconds") != 120
            or manifest["resource_request"]["timeout_seconds"] != 900):
        raise RuntimeError("Frozen NATURAL17 external controls differ")
    candidate.validate_sources(manifest)
    return plan, manifest


def returned_owner(manifest: dict, plan: dict, *, current: dict | None = None) -> dict:
    """Link both launcher receipts to one live invocation before any action."""
    launch_path = OUT / "launch.json"
    lease_path = OUT / "lease_invocation.json"
    launch = json.loads(launch_path.read_text())
    lease_invocation = json.loads(lease_path.read_text())
    match = RETURNED_UNIT.fullmatch(launch.get("stderr", ""))
    if (launch.get("returncode") != 0 or launch.get("stdout") != ""
            or launch.get("argv") != systemd_command(manifest)
            or match is None
            or launch.get("source_sha256", {}).get(
                "grpo_workstation_lab/orchestration/natural17_bf16_false_exec_v1.py") !=
                manifest["code_sha256"]["grpo_workstation_lab/orchestration/natural17_bf16_false_exec_v1.py"]
            or launch.get("source_sha256", {}).get(
                "grpo_workstation_lab/experiments/NATURAL17BF16FALSEV1/manifest.json") !=
                candidate.replay.file_sha(candidate.MANIFEST)
            or lease_invocation.get("returncode") != 0
            or lease_invocation.get("argv") != plan["gpu_lease_command"]):
        raise RuntimeError("Returned launcher or outer lease identity unresolved")
    try:
        lease = json.loads(lease_invocation["stdout"].strip())
        pid = int(lease["main_pid_at_launch"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Parent lease stdout identity unresolved") from exc
    if (lease.get("id") != manifest["id"] or lease.get("unit") != UNIT
            or lease.get("gpu_uuids") != manifest["resource_request"]["gpu_uuids"]
            or lease.get("artifact_root") != str(OUT)
            or lease.get("timeout_seconds") != 900 or pid <= 1):
        raise RuntimeError("Returned parent lease differs from frozen experiment")
    row = properties() if current is None else current
    cgroup = row.get("ControlGroup", "")
    invocation = match.group(1)
    if (row.get("ActiveState") != "active"
            or row.get("InvocationID") != invocation
            or row.get("MainPID") != str(pid)
            or UNIT not in Path(cgroup).parts):
        raise RuntimeError("Returned invocation differs from current same-name unit")
    start_path = OUT / "main_start.json"
    starts = []
    for attempt in range(20):
        if start_path.is_file():
            starts = unit_start_events()
            if len(starts) == 1 and starts[0].get("__CURSOR"):
                break
        if attempt < 19:
            time.sleep(0.25)
            observed = properties()
            if (observed.get("ActiveState") != "active"
                    or observed.get("InvocationID") != invocation
                    or observed.get("MainPID") != str(pid)
                    or observed.get("ControlGroup") != cgroup):
                raise RuntimeError("Returned A changed while awaiting start proof")
    if not start_path.is_file():
        raise RuntimeError("Exact main-process start receipt unavailable")
    start = json.loads(start_path.read_text())
    if (start.get("invocation_id") != invocation or start.get("main_pid") != pid
            or type(start.get("main_pid_start_ticks")) is not int
            or start["main_pid_start_ticks"] <= 0
            or cgroup not in start.get("cgroup_text", "")):
        raise RuntimeError("Main-process start receipt differs from A")
    if (len(starts) != 1 or not starts[0].get("__CURSOR")):
        raise RuntimeError("Original A manager start record unavailable")
    return {"unit": UNIT, "invocation_id": invocation, "main_pid": pid,
            "control_group": cgroup,
            "unit_start_cursor": starts[0]["__CURSOR"],
            "main_pid_start_ticks": start["main_pid_start_ticks"],
            "main_start_sha256": candidate.replay.file_sha(start_path),
            "launch_sha256": candidate.replay.file_sha(launch_path),
            "lease_invocation_sha256": candidate.replay.file_sha(lease_path),
            "manifest_sha256": candidate.replay.file_sha(candidate.MANIFEST)}


def save_owner(owner: dict) -> None:
    path = OUT / "monitor_ownership.json"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(owner, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def stop_exact(owner: dict, reason: str) -> None:
    if (json.loads((OUT / "monitor_ownership.json").read_text()) != owner
            or candidate.replay.file_sha(OUT / "launch.json") != owner["launch_sha256"]
            or candidate.replay.file_sha(OUT / "lease_invocation.json") !=
                owner["lease_invocation_sha256"]):
        raise RuntimeError("Durable returned-invocation owner changed")
    row = properties()
    if (row.get("ActiveState") != "active" or
            row.get("InvocationID") != owner["invocation_id"] or
            row.get("ControlGroup") != owner["control_group"] or
            row.get("MainPID") != str(owner["main_pid"])):
        raise RuntimeError("Unit identity changed; refusing foreign stop")
    path = OUT / "monitor_stop_intent.json"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump({**owner, "reason": reason}, stream)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    row = properties()
    if (row.get("ActiveState") != "active" or
            row.get("InvocationID") != owner["invocation_id"] or
            row.get("ControlGroup") != owner["control_group"] or
            row.get("MainPID") != str(owner["main_pid"])):
        raise RuntimeError("Unit identity changed after stop intent")
    subprocess.run(["systemctl", "--user", "stop", UNIT], check=True, timeout=90)


def checked_suffix_pass(report: dict) -> bool:
    """Check the four saved prefix screens against the frozen labels and limits."""
    prefixes = report.get("sampled_suffix_invariance")
    expected = candidate.replay.PREFIX_ACTION_INDICES
    if type(prefixes) is not dict or set(prefixes) != set(expected):
        raise RuntimeError("Fixed sampled suffix checks missing")
    passed = []
    for label, index in expected.items():
        item = prefixes[label]
        if type(item) is not dict or item.get("shared_action_count") != index + 1 or \
                item.get("selected_action_index") != index:
            raise RuntimeError("Sampled suffix position or count differs")
        mean = item.get("mean_absolute_nats")
        maximum = item.get("max_absolute_nats")
        selected = item.get("selected_absolute_delta_nats")
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                for value in (mean, maximum, selected))
                or mean > maximum + 1e-12 or selected > maximum + 1e-12):
            raise RuntimeError("Sampled suffix numerical record invalid")
        within = (mean <= candidate.replay.MEAN_LIMIT and
                  maximum <= candidate.replay.MAX_LIMIT)
        if item.get("within_predeclared_limits") is not within:
            raise RuntimeError("Sampled suffix saved gate contradicts scores")
        passed.append(within)
    return all(passed)


def checked_precision_scores(report, rank, owner, binding, frozen):
    """Link every saved flag and score vector to the actual selected worker."""
    full = report["comparison"]["learner_raw_logprobs"]
    ids = frozen["prompt"] + frozen["generated"]
    for label in candidate.LABELS:
        count = 183 if label == "full" else candidate.replay.PREFIX_ACTION_INDICES[label] + 1
        path = OUT / f"precision_rank_{rank}_{label}.json"
        if not path.is_file():
            raise RuntimeError("Actual precision score receipt missing")
        saved = json.loads(path.read_text())
        scores = saved.get("scores")
        expected_ids = ids[:1302 + count]
        if (saved.get("experiment_id") != "NATURAL17BF16FALSEV1"
                or saved.get("rank") != rank or saved.get("label") != label
                or saved.get("gpu_uuid") != candidate.replay.UUIDS[rank]
                or saved.get("pid") != binding["workers"][candidate.replay.UUIDS[rank]]
                or type(saved.get("start_ticks")) is not int or saved["start_ticks"] <= 0
                or saved.get("invocation_id") != owner["invocation_id"]
                or saved.get("manifest_sha256") != owner["manifest_sha256"]
                or saved.get("bf16_reduction_before") is not False
                or saved.get("bf16_reduction_after") is not False
                or saved.get("optimizer_step") is not False
                or saved.get("action_positions") != list(range(1302, 1302 + count))
                or saved.get("input_ids_sha256") != candidate.replay.digest(json.dumps(
                    expected_ids, separators=(",", ":")).encode())
                or saved.get("score_count") != count or type(scores) is not list
                or len(scores) != count
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in scores)
                or saved.get("score_array_sha256") != candidate.replay.digest(json.dumps(
                    scores, separators=(",", ":")).encode())):
            raise RuntimeError("Actual precision worker/flag/score identity differs")
        if label == "full":
            if scores != full:
                raise RuntimeError("Actual full precision scores differ from rank report")
        elif report["sampled_suffix_invariance"][label] != candidate.replay.compare_prefix(
                full, scores, count - 1):
            raise RuntimeError("Actual prefix precision scores contradict suffix report")


def terminal_result(row: dict, owner: dict, manifest: dict) -> dict:
    """Verify exact A and all saved outputs before classifying terminal status."""
    if (row.get("ActiveState") not in {"inactive", "failed"}
            or row.get("InvocationID") not in {"", owner["invocation_id"]}
            or row.get("MainPID") != "0"
            or row.get("ControlGroup") != ""
            or original_process_or_cgroup_alive(owner)):
        raise RuntimeError("Returned invocation lacks exact terminal proof")
    start_path, exit_path = OUT / "main_start.json", OUT / "main_exit.json"
    if (not start_path.is_file() or not exit_path.is_file()
            or candidate.replay.file_sha(start_path) != owner["main_start_sha256"]):
        raise RuntimeError("Exact A main-process receipt missing or changed")
    start, ended = json.loads(start_path.read_text()), json.loads(exit_path.read_text())
    expected = {"invocation_id": owner["invocation_id"],
                "main_pid": owner["main_pid"],
                "main_pid_start_ticks": owner["main_pid_start_ticks"]}
    if (any(start.get(key) != value or ended.get(key) != value
            for key, value in expected.items())
            or start.get("cgroup_text") != ended.get("cgroup_text")
            or start.get("start_monotonic_ns") != ended.get("start_monotonic_ns")
            or type(ended.get("exit_monotonic_ns")) is not int
            or ended["exit_monotonic_ns"] < start["start_monotonic_ns"]
            or type(ended.get("returncode")) is not int
            or ended["returncode"] not in {0, 1}):
        raise RuntimeError("Original A main process exit code unresolved")
    starts = unit_start_events()
    if (len(starts) != 1 or starts[0].get("__CURSOR") !=
            owner.get("unit_start_cursor")):
        raise RuntimeError("Same-name service start turnover or journal proof unavailable")
    if not (OUT / "monitor_worker_binding.json").is_file():
        raise RuntimeError("Replay ended without exact six-GPU worker binding")
    binding = json.loads((OUT / "monitor_worker_binding.json").read_text())
    if (binding.get("invocation_id") != owner["invocation_id"]
            or binding.get("control_group") != owner["control_group"]
            or set(binding.get("workers", {})) !=
                set(manifest["resource_request"]["gpu_uuids"])):
        raise RuntimeError("Saved six-GPU worker binding differs")
    summary_path = OUT / "replay.json"
    if not summary_path.is_file():
        raise RuntimeError("Replay ended without summary")
    summary = json.loads(summary_path.read_text())
    frozen = candidate.validate_capture(candidate.CAPTURE, manifest)
    server_scores = frozen["server_scores"]
    action_sha256 = candidate.replay.digest(json.dumps(
        frozen["generated"], separators=(",", ":")).encode())
    rank_results = summary.get("rank_results") or []
    if (summary.get("replay_manifest_sha256") != owner["manifest_sha256"]
            or summary.get("input_manifest_sha256") != owner["manifest_sha256"]
            or summary.get("action_capture_sha256") !=
                manifest["natural17_sha256"]["natural_join.json"]
            or summary.get("v3_contract_sha256") != manifest["contract_sha256"]
            or summary.get("optimizer_step") is not False
            or summary.get("qualified_for_optimizer") is not False
            or summary.get("full_per_action_prefix_invariance_verified") is not False
            or len(rank_results) != 6
            or sorted(x.get("rank") for x in rank_results) != list(range(6))):
        raise RuntimeError("Replay summary identity or no-update contract differs")
    parity_flags = []
    suffix_flags = []
    for item in rank_results:
        rank = item["rank"]
        path = OUT / f"rank_{rank}.json"
        if (not path.is_file() or item.get("rank_report_sha256") !=
                candidate.replay.file_sha(path)):
            raise RuntimeError("Rank report hash or count differs")
        report = json.loads(path.read_text())
        comparison = report.get("comparison") or {}
        scores = comparison.get("learner_raw_logprobs") or []
        if (report.get("rank") != rank or report.get("replay_manifest_sha256") !=
                owner["manifest_sha256"] or report.get("optimizer_step") is not False
                or report.get("qualified_for_optimizer") is not False
                or report.get("input_manifest_sha256") != owner["manifest_sha256"]
                or report.get("action_capture_sha256") !=
                    manifest["natural17_sha256"]["natural_join.json"]
                or report.get("v3_contract_sha256") != manifest["contract_sha256"]
                or report.get("local_base_sha256") != manifest["base_sha256"]
                or report.get("rank_identity", {}).get("gpu_uuid") !=
                    manifest["resource_request"]["gpu_uuids"][rank]
                or report.get("action_token_ids_sha256") != action_sha256
                or report.get("prompt_length") != 1302
                or report.get("generated_action_count") != 183
                or report.get("mask") != frozen["context"]
                or report.get("policy") != "exact packed QAT base + zero rank32 q/v LoRA"
                or report.get("attention_backend") != "math_sdpa"
                or report.get("root_fsdp_forward") is not True
                or report.get("full_per_action_prefix_invariance_verified") is not False
                or report.get("gradient_sensitivity_measured") is not False
                or len(scores) != 183
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in scores)):
            raise RuntimeError("Rank report numerical or no-update record differs")
        recomputed = candidate.replay.compare_scores(server_scores, scores)
        if comparison != recomputed:
            raise RuntimeError("Rank action scores or frozen 0.02/0.10 gate differ")
        parity = recomputed["within_predeclared_limits"]
        suffix = checked_suffix_pass(report)
        if item.get("parity_pass") is not parity or item.get("suffix_sample_pass") is not suffix:
            raise RuntimeError("Rank-to-summary numerical or suffix flags differ")
        parity_flags.append(parity)
        suffix_flags.append(suffix)
    for item in rank_results:
        rank = item["rank"]
        report = json.loads((OUT / f"rank_{rank}.json").read_text())
        checked_precision_scores(report, rank, owner, binding, frozen)
    status = summary.get("status")
    passed = all(parity_flags) and all(suffix_flags)
    if (summary.get("all_six_per_rank_action_parity_pass") is not all(parity_flags)
            or summary.get("all_six_sampled_suffix_checks_pass") is not all(suffix_flags)
            or status != ("passed_bounded_replay" if passed else "failed_numerical_gate")):
        raise RuntimeError("Replay summary contradicts six rank gates")
    if passed:
        if ended["returncode"] != 0:
            raise RuntimeError("Original A main process did not exit successfully")
        if (row.get("ActiveState") != "inactive" or row.get("Result") != "success"
                or row.get("ExecMainStatus") != "0"):
            raise RuntimeError("Prewritten passing replay files belong to failed unit")
        return {"classification": "passed_bounded_replay", "systemd_result": "success"}
    if (status == "failed_numerical_gate" and ended["returncode"] == 1
            and row.get("ActiveState") == "failed" and row.get("Result") == "exit-code"
            and row.get("ExecMainStatus") == "1"):
        return {"classification": "failed_numerical_gate", "systemd_result": "exit-code",
                "optimizer_step": False, "qualified_for_optimizer": False}
    raise RuntimeError("Replay infrastructure or terminal status differs")


def log_state(path: Path, previous_size: int) -> tuple[str, int, bytes]:
    """An absent or replaced log is a monitored state, never an exception leak."""
    try:
        size = path.stat().st_size
        if size < previous_size:
            return "truncated", size, b""
        if size == previous_size:
            return "same", size, b""
        return "changed", size, path.read_bytes()[-8192:]
    except OSError:
        return "missing", previous_size, b""


def selected_workers(uuids: set[str], cgroup: str) -> dict[str, int]:
    root = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    members = set()
    for folder in (root, *(p for p in root.rglob("*") if p.is_dir())):
        members.update(int(x) for x in (folder / "cgroup.procs").read_text().split())
    row = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                          "--format=csv,noheader"], capture_output=True, text=True,
                         check=True, timeout=8)
    seen = {}
    for line in row.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid = (x.strip() for x in line.split(",", 1))
        if uuid in uuids:
            if uuid in seen or int(pid) not in members:
                raise RuntimeError("Selected GPU has duplicate or foreign compute worker")
            seen[uuid] = int(pid)
    return seen


def gpu_free_gate(uuids: set[str]) -> None:
    row = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         check=True, timeout=8)
    free = {}
    for line in row.stdout.splitlines():
        uuid, mib = (x.strip() for x in line.split(",", 1))
        if uuid in uuids:
            free[uuid] = int(mib)
    if set(free) != uuids or any(mib < 2048 for mib in free.values()):
        raise RuntimeError("Selected GPU physical free memory below 2 GiB")


def run() -> None:
    plan, manifest = check_plan()
    if (OUT / "monitor_stop_intent.json").exists():
        raise RuntimeError("Prior stop intent requires parent reconciliation")
    owner = returned_owner(manifest, plan)
    save_owner(owner)
    invocation = owner["invocation_id"]
    cgroup = owner["control_group"]
    started = time.monotonic()
    last_progress = started
    last_size = -1
    missing_since = None
    forward = False
    bound_workers = None
    uuids = set(manifest["resource_request"]["gpu_uuids"])
    while time.monotonic() - started < 900:
        row = properties()
        if row.get("ActiveState") not in {"active", "activating"}:
            terminal = terminal_result(row, owner, manifest)
            path = OUT / "monitor_terminal.json"
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w") as stream:
                json.dump({**terminal, "invocation_id": owner["invocation_id"],
                           "manifest_sha256": owner["manifest_sha256"]}, stream)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            return
        if (row.get("InvocationID") != invocation or row.get("ControlGroup") != cgroup
                or row.get("MainPID") != str(owner["main_pid"])):
            raise RuntimeError("Returned replay invocation/PID/cgroup turnover")
        try:
            telemetry = sample(uuids, UNIT)
            workers = selected_workers(uuids, cgroup)
            gpu_free_gate(uuids)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            stop_exact(owner, f"resource_probe_failed:{type(error).__name__}")
            return
        if len(workers) == 6:
            if bound_workers is None:
                bound_workers = workers
                path = OUT / "monitor_worker_binding.json"
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "w") as stream:
                    json.dump({"unit": UNIT, "invocation_id": invocation,
                               "control_group": cgroup, "workers": workers}, stream)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            elif workers != bound_workers:
                stop_exact(owner, "selected_worker_turnover")
                return
        elif bound_workers is not None and workers:
            stop_exact(owner, "selected_worker_loss")
            return
        if (row.get("MemorySwapCurrent") not in {"0", "0B"}
                or telemetry["host_memory"]["MemAvailable_kib"] < 40 * 1024 * 1024
                or telemetry["disk_free_bytes"] < 100 * 1024**3):
            stop_exact(owner, "host_pressure_or_swap")
            return
        state, size, tail = log_state(OUT / "unit.log", last_size)
        if state == "missing":
            if missing_since is None:
                missing_since = time.monotonic()
            elif time.monotonic() - missing_since >= 30:
                stop_exact(owner, "unit_log_missing_30s")
                return
        elif state == "truncated":
            stop_exact(owner, "unit_log_truncated")
            return
        else:
            missing_since = None
        if state == "changed":
            last_progress = time.monotonic()
            last_size = size
            # The root scorer writes this synchronized boundary immediately
            # before its full 1,485-token forward.
            if b'"phase": "before_full_forward"' in tail:
                forward = True
        if time.monotonic() - last_progress > (120 if forward else 600):
            stop_exact(owner, "forward_stall" if forward else "load_stall")
            return
        time.sleep(5)
    stop_exact(owner, "hard_cap")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan, _ = check_plan()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "unit": UNIT,
                          "manifest_sha256": plan["manifest_sha256"]}))
    else:
        run()


if __name__ == "__main__":
    main()
