#!/usr/bin/python3
"""Exact-unit, six-worker monitor for the bounded BF16 shape diagnostic."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from stack_monitor import System as BaseSystem

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / "experiments/LEARNERBF16SHAPEV1"
UNIT = "grpo-lab-learnerbf16shapev1.service"
PHASES = ("after_load", "after_true_A", "after_true_B", "after_false_A", "after_false_B", "after_false_B_repeat")
LABELS = ("true_A", "true_B", "false_A", "false_B", "false_B_repeat")
GPU_UUIDS = (
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445",
    "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
    "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
)
GPU_COMMAND = ["/usr/bin/env", "QAT_LAB_GPU_LEASE=1",
               "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5",
               str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone",
               "--nnodes=1", "--nproc_per_node=6",
               str(LAB / "adapters/learner_bf16_shape_v1.py")]
GPU_SOURCE_SHA256 = "25ddcdb62575c6d006392f9731895818b73a79e08e1ec5d47a930c9d578763c5"
MAX_WORKER_QUERY_BYTES = 65536


class WorkerAnomaly(RuntimeError):
    def __init__(self, branch, raw, line="", uuid=None, pid=None, proc_state=None,
                 stderr="", returncode=0):
        super().__init__(f"Selected GPU worker anomaly: {branch}")
        self.branch = branch
        self.raw = raw
        self.line = line
        self.uuid = uuid
        self.pid = pid
        self.proc_state = proc_state
        self.stderr = stderr
        self.returncode = returncode

    @property
    def retryable(self):
        return self.branch in {"known_proc_missing", "duplicate_known"}

    def row(self):
        return {"schema_version": 1, "branch": self.branch, "raw_stdout": self.raw,
                "raw_stderr": self.stderr, "offending_line": self.line,
                "gpu_uuid": self.uuid, "pid": self.pid, "proc_state": self.proc_state,
                "query_returncode": self.returncode, "retryable": self.retryable}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def atomic_new(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(row, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def expected_gpu_command(launch):
    req = launch["resource_request"]
    return ["systemd-run", "--user", f"--unit={UNIT}",
            f"--property=RuntimeMaxSec={req['timeout_seconds']}",
            "--property=KillMode=control-group", "--property=Restart=no",
            f"--property=CPUQuota={req['cpu_threads'] * 100}%",
            f"--property=MemoryMax={int((req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib']) * 1024**3)}",
            "--property=MemorySwapMax=0",
            f"--property=StandardOutput=append:{OUT / 'unit.log'}",
            f"--property=StandardError=append:{OUT / 'unit.log'}", *launch["command"]]


def expected_aux_command(kind):
    if kind not in {"monitor", "telemetry"}:
        raise ValueError("Unknown auxiliary unit")
    suffix = f"grpo-lab-learnerbf16shapev1-{kind}.service"
    log = OUT / f"{kind}_unit.log"
    program = (["/usr/bin/python3", str(LAB / "orchestration/learner_bf16_shape_v1_monitor.py")]
               if kind == "monitor" else
               ["/home/kd/anaconda3/bin/python", str(LAB / "orchestration/sample_resource.py"),
                "LEARNERBF16SHAPEV1", "--interval-seconds", "5"])
    return ["systemd-run", "--user", f"--unit={suffix}",
            "--property=RuntimeMaxSec=1200", "--property=Restart=no",
            "--property=CPUQuota=100%", "--property=MemoryMax=1073741824",
            f"--property=StandardOutput=append:{log}",
            f"--property=StandardError=append:{log}", *program]


def verify_frozen_plan():
    if not isinstance(GPU_SOURCE_SHA256, str) or re.fullmatch(r"[0-9a-f]{64}", GPU_SOURCE_SHA256) is None:
        raise RuntimeError("BF16 adapter source hash is not pinned")
    manifest = json.loads((OUT / "manifest.json").read_text())
    launch = json.loads((OUT / "launch_manifest.json").read_text())
    plan = json.loads((OUT / "external_controls_plan.json").read_text())
    if (manifest.get("id") != "LEARNERBF16SHAPEV1" or launch.get("id") != manifest["id"]
            or launch.get("command") != GPU_COMMAND
            or launch.get("controlled_manifest_sha256") != sha(OUT / "manifest.json")
            or launch.get("resource_request", {}).get("gpu_uuids") != list(GPU_UUIDS)
            or plan.get("manifest_sha256") != sha(OUT / "manifest.json")
            or plan.get("launch_manifest_sha256") != sha(OUT / "launch_manifest.json")
            or plan.get("monitor_source_sha256") != sha(__file__)
            or plan.get("monitor_test_sha256") != sha(LAB / "tests/test_learner_bf16_shape_v1_monitor.py")
            or plan.get("lease_source_sha256") != sha(LAB / "orchestration/lease_run.py")
            or plan.get("telemetry_source_sha256") != sha(LAB / "orchestration/sample_resource.py")
            or plan.get("gpu_systemd_command") != expected_gpu_command(launch)
            or plan.get("monitor_command") != expected_aux_command("monitor")
            or plan.get("telemetry_command") != expected_aux_command("telemetry")
            or plan.get("gpu_lease_command") != ["/home/kd/anaconda3/bin/python",
                "grpo_workstation_lab/orchestration/lease_run.py",
                "grpo_workstation_lab/experiments/LEARNERBF16SHAPEV1/launch_manifest.json"]
            or plan.get("sample_interval_seconds") != 5
            or plan.get("load_no_progress_seconds") != 600
            or plan.get("forward_no_progress_seconds") != 120
            or plan.get("hard_cap_seconds") != 1200):
        raise RuntimeError("Frozen BF16 launch/control bytes differ")
    source = Path(launch["command"][-1])
    if (source != LAB / "adapters/learner_bf16_shape_v1.py"
            or manifest["source_sha256"][str(source.relative_to(ROOT))] != GPU_SOURCE_SHA256
            or sha(source) != GPU_SOURCE_SHA256):
        raise RuntimeError("Frozen BF16 entry source differs")
    for name, expected in manifest["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Frozen BF16 source changed: {name}")
    return manifest, launch, plan


def verify_launch_receipts(launch, plan):
    inner = json.loads((OUT / "launch.json").read_text())
    outer = json.loads((OUT / "lease_invocation.json").read_text())
    if inner.get("returncode") != 0 or inner.get("argv") != plan["gpu_systemd_command"]:
        raise RuntimeError("Resolved GPU launch differs")
    pins = inner.get("source_sha256", {})
    for path in (OUT / "launch_manifest.json", LAB / "adapters/learner_bf16_shape_v1.py"):
        if pins.get(str(path.relative_to(ROOT))) != sha(path):
            raise RuntimeError("GPU source snapshot differs")
    if outer.get("returncode") != 0 or outer.get("argv") != plan["gpu_lease_command"]:
        raise RuntimeError("Outer lease invocation differs")
    try:
        lease = json.loads(outer["stdout"].strip())
        pid = int(lease["main_pid_at_launch"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError("Outer lease stdout malformed") from error
    if (lease.get("id") != "LEARNERBF16SHAPEV1" or lease.get("unit") != UNIT
            or lease.get("gpu_uuids") != list(GPU_UUIDS)
            or lease.get("artifact_root") != str(OUT)
            or lease.get("timeout_seconds") != 1200 or pid <= 1):
        raise RuntimeError("Outer lease identity differs")
    return pid


def verify_aux_launch(plan):
    row = json.loads((OUT / "external_controls_launch.json").read_text())
    launches = row.get("launches")
    if (not isinstance(launches, list) or len(launches) != 2 or
            {entry.get("name") for entry in launches} !=
            {"monitor_command", "telemetry_command"}):
        raise RuntimeError("External unit launch receipts missing")
    for entry in launches:
        if entry.get("returncode") != 0 or entry.get("argv") != plan[entry["name"]]:
            raise RuntimeError("External unit launch argv differs")


def phase_scores_row(path, rank, label, manifest_sha, worker, variant_sha,
                     invocation_id, marker=None):
    if path.stat().st_size > 65536:
        raise RuntimeError("Phase score receipt oversized")
    try:
        row = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError("Malformed phase score receipt") from error
    scores = row.get("scores")
    if (row.get("schema_version") != 1 or row.get("experiment_id") != "LEARNERBF16SHAPEV1"
            or row.get("rank") != rank or row.get("label") != label
            or row.get("manifest_sha256") != manifest_sha
            or row.get("variant_id_sha256") != variant_sha
            or row.get("gpu_uuid") != GPU_UUIDS[rank]
            or row.get("pid") != worker["pid"]
            or row.get("start_ticks") != worker["start_ticks"]
            or row.get("invocation_id") != invocation_id
            or not isinstance(scores, list) or len(scores) != 92
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in scores)
            or row.get("score_array_sha256") != ids_sha(scores)
            or row.get("bf16_reduced_precision_reduction_readback") is not label.startswith("true_")
            or type(row.get("monotonic_ns")) is not int
            or row["monotonic_ns"] <= 0):
        raise RuntimeError("Phase score identity/hash differs")
    if marker is not None and (row["score_array_sha256"] != marker["score_array_sha256"]
                               or row["monotonic_ns"] >= marker["monotonic_ns"]):
        raise RuntimeError("Phase marker lacks preceding bound scores")
    return row


def phase_row(path, rank, phase, manifest_sha, worker, variant_hashes, invocation_id):
    label = phase[6:] if phase != "after_load" else None
    source_label = "B" if label and label.endswith("B_repeat") else label[-1:] if label else None
    expected_variant = None if label is None else variant_hashes[source_label]
    try:
        row = json.loads(path.read_text())
    except FileNotFoundError:
        if phase != "after_load":
            score_path = path.parent / f"phase_scores_rank_{rank}_{phase[6:]}.json"
            if score_path.exists():
                phase_scores_row(score_path, rank, label, manifest_sha, worker,
                                 expected_variant, invocation_id)
        return None
    except (OSError, ValueError) as error:
        raise RuntimeError("Malformed phase receipt") from error
    if (row.get("schema_version") != 1 or row.get("experiment_id") != "LEARNERBF16SHAPEV1"
            or row.get("rank") != rank or row.get("phase") != phase
            or row.get("manifest_sha256") != manifest_sha
            or row.get("gpu_uuid") != GPU_UUIDS[rank]
            or row.get("pid") != worker["pid"]
            or row.get("start_ticks") != worker["start_ticks"]
            or row.get("invocation_id") != invocation_id
            or row.get("variant_id_sha256") != expected_variant
            or (phase != "after_load" and
                row.get("bf16_reduced_precision_reduction_readback") is not label.startswith("true_"))
            or (phase == "after_load") != (row.get("score_array_sha256") is None)
            or not isinstance(row.get("monotonic_ns"), int)
            or row["monotonic_ns"] <= 0):
        raise RuntimeError("Phase receipt identity/hash differs")
    if phase != "after_load":
        score_path = path.parent / f"phase_scores_rank_{rank}_{phase[6:]}.json"
        if not score_path.exists():
            raise RuntimeError("Phase marker lacks durable score receipt")
        phase_scores_row(score_path, rank, phase[6:], manifest_sha, worker,
                         expected_variant, invocation_id, row)
    return row


def expected_cross_architecture(reports):
    groups = {"5090": (0, 1, 5), "4090": (2, 3, 4)}
    output = {}
    for mode in ("true", "false"):
        delta = [item["within_mode_A_minus_B"][mode] for item in reports]
        means = {arch: [sum(delta[rank][i] for rank in ranks) / len(ranks)
                        for i in range(92)] for arch, ranks in groups.items()}
        output[mode] = {
            "mean_delta_by_architecture": means,
            "max_5090_minus_4090_abs_nats": max(abs(a - b) for a, b in
                                                 zip(means["5090"], means["4090"])),
            "max_within_architecture_spread_nats": {
                arch: max(abs(delta[a][i] - delta[b][i])
                          for a in ranks for b in ranks for i in range(92))
                for arch, ranks in groups.items()},
            "same_input_scores": {}}
        for label in ("A", "B"):
            key = f"{mode}_{label}"
            raw_means = {arch: [sum(reports[rank]["scores"][key][i] for rank in ranks)
                                / len(ranks) for i in range(92)]
                         for arch, ranks in groups.items()}
            output[mode]["same_input_scores"][label] = {
                "mean_by_architecture": raw_means,
                "max_5090_minus_4090_abs_nats": max(abs(a - b) for a, b in
                                                     zip(raw_means["5090"],
                                                         raw_means["4090"]))}
    return output


def valid_terminal_result(manifest, unit, worker_receipt):
    try:
        result = json.loads((OUT / "result.json").read_text())
        reports = []
        for rank in range(6):
            path = OUT / f"rank_{rank}.json"
            row = json.loads(path.read_text())
            worker = worker_receipt["workers"][GPU_UUIDS[rank]][0]
            if (row.get("id") != "LEARNERBF16SHAPEV1" or row.get("rank") != rank
                    or row.get("manifest_sha256") != sha(OUT / "manifest.json")
                    or row.get("rank_identity", {}).get("gpu_uuid") != GPU_UUIDS[rank]
                    or row.get("base_sha256") != manifest["base_sha256"]
                    or row.get("optimizer_step") is not False
                    or row.get("qualified_for_optimizer") is not False
                    or row.get("attention_backend") != "math_sdpa"
                    or row.get("initial_bf16_flag") is not row.get("final_bf16_flag")
                    or set(row.get("score_array_sha256", {})) != set(LABELS)
                    or set(row.get("mask_rows_sha256", {})) != set(LABELS)
                    or row.get("variant_id_sha256") != manifest["variant_id_sha256"]
                    or row.get("comparison", {}).get("interpretation") not in
                       {"baseline_not_reproduced", "false_repeat_unstable",
                        "reduction_flag_changes_shape_difference",
                        "reduction_flag_not_decisive", "baseline_mask_not_reproduced",
                        "false_mask_mismatch"}
                    or row["comparison"].get("v3_parity_gate") != "still_failed_unchanged"):
                return False
            prior_ns = 0
            scores = {}
            for phase in PHASES:
                marker = phase_row(OUT / f"phase_rank_{rank}_{phase}.json", rank,
                                   phase, sha(OUT / "manifest.json"), worker,
                                   manifest["variant_id_sha256"], unit["invocation_id"])
                if (marker is None or marker.get("invocation_id") != unit["invocation_id"]
                        or marker["monotonic_ns"] < prior_ns
                        or (phase != "after_load" and marker["score_array_sha256"] !=
                            row["score_array_sha256"][phase[6:]])):
                    return False
                if phase != "after_load":
                    label = phase[6:]
                    scores[label] = phase_scores_row(
                        OUT / f"phase_scores_rank_{rank}_{label}.json", rank, label,
                        sha(OUT / "manifest.json"), worker,
                        manifest["variant_id_sha256"]["B" if label.endswith("B_repeat")
                                                        else label[-1]],
                        unit["invocation_id"], marker)["scores"]
                prior_ns = marker["monotonic_ns"]
            comparison = row["comparison"]
            gathered = {"rank": rank, "report_sha256": sha(path),
                        "baseline_reproduced":
                            comparison["baseline_true_reproduced"] and
                            comparison["mask_relations"]["true_matches_v2"],
                        "baseline_scores_reproduced":
                            comparison["baseline_true_reproduced"],
                        "baseline_masks_reproduced":
                            comparison["mask_relations"]["true_matches_v2"],
                        "false_masks_match":
                            comparison["mask_relations"]["false_matches_true_and_repeat"],
                        "false_repeat_stable":
                            comparison["false_repeat_max_abs_nats"] <= 2e-5,
                        "within_mode_A_minus_B": comparison["within_mode_A_minus_B"],
                        "scores": scores}
            if (set(gathered["within_mode_A_minus_B"]) != {"true", "false"}
                    or any(len(values) != 92 or not all(math.isfinite(x) for x in values)
                           for values in gathered["within_mode_A_minus_B"].values())):
                return False
            reports.append(gathered)
        return (result.get("id") == "LEARNERBF16SHAPEV1"
                and result.get("manifest_sha256") == sha(OUT / "manifest.json")
                and result.get("ranks") == reports
                and result.get("optimizer_step") is False
                and result.get("qualified_for_optimizer") is False
                and result.get("v3_parity_gate") == "still_failed_unchanged"
                and result.get("all_rank_true_baseline_reproduced") is
                    all(item["baseline_reproduced"] for item in reports)
                and result.get("all_rank_false_repeat_stable") is
                    all(item["false_repeat_stable"] for item in reports)
                and result.get("all_rank_false_masks_match") is
                    all(item["false_masks_match"] for item in reports)
                and result.get("cross_rank_interpretation_allowed") is
                    all(item["baseline_reproduced"] and item["false_repeat_stable"]
                        and item["false_masks_match"] for item in reports)
                and result.get("cross_architecture") == expected_cross_architecture(reports)
                and worker_receipt.get("invocation_id") == unit["invocation_id"]
                and worker_receipt.get("main_pid") == unit["main_pid"]
                and worker_receipt.get("main_start_ticks") == unit["main_start_ticks"]
                and worker_receipt.get("cgroup") == unit["cgroup"])
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
        return False


class System(BaseSystem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.unit = UNIT

    def properties(self):
        raw = subprocess.check_output(["systemctl", "--user", "show", UNIT,
            "-p", "ActiveState", "-p", "ControlGroup", "-p", "InvocationID",
            "-p", "MainPID", "-p", "NRestarts", "-p", "Result", "-p", "ExecMainStatus"], text=True)
        return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)

    def main_identity(self, pid, cgroup, command):
        start = self.identity(pid, cgroup)
        if start is None:
            raise RuntimeError("Main PID outside owned cgroup")
        proc = self.proc_root / str(pid)
        argv = [part.decode() for part in proc.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
        env = set(proc.joinpath("environ").read_bytes().split(b"\0"))
        if (argv[1:] != command[4:] or
                proc.joinpath("exe").resolve(strict=True) !=
                Path(ROOT / "benchmarks/.venv/bin/python").resolve()
                or not {x.encode() for x in command[1:4]}.issubset(env)):
            raise RuntimeError("Main PID exact command/environment differs")
        return pid, start

    def free_mib(self):
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                       "--format=csv,noheader,nounits"], text=True, timeout=3)
        values = {}
        for line in raw.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) != 2:
                raise RuntimeError("Malformed GPU free reading")
            index, free = (int(x) for x in fields)
            if index in range(6):
                if index in values:
                    raise RuntimeError("Duplicate GPU free reading")
                values[index] = free
        if set(values) != set(range(6)):
            raise RuntimeError("Selected GPU free reading missing")
        return values

    def selected_workers(self, cgroup, prior_workers=None):
        try:
            result = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                     "--format=csv,noheader"], text=True,
                                    capture_output=True, timeout=3, check=False)
        except subprocess.TimeoutExpired as exc:
            raise WorkerAnomaly("query_timeout", str(exc.stdout or "")[:MAX_WORKER_QUERY_BYTES],
                                stderr=str(exc.stderr or "")[:4096], returncode=None) from exc
        raw = result.stdout
        stderr = result.stderr[:4096]
        if len(raw.encode()) > MAX_WORKER_QUERY_BYTES:
            raise WorkerAnomaly("query_oversized", raw[:MAX_WORKER_QUERY_BYTES], stderr=stderr)
        if result.returncode:
            raise WorkerAnomaly("query_failed", raw, stderr=stderr,
                                returncode=result.returncode)
        found = {uuid: {} for uuid in GPU_UUIDS}
        pending_retry = None
        for line in raw.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) != 2:
                raise WorkerAnomaly("malformed_row", raw, line, stderr=stderr)
            uuid, pid_text = fields
            if uuid in found:
                try:
                    pid = int(pid_text)
                except ValueError as exc:
                    raise WorkerAnomaly("invalid_pid", raw, line, uuid, stderr=stderr) from exc
                if pid <= 1:
                    raise WorkerAnomaly("invalid_pid", raw, line, uuid, pid, stderr=stderr)
                known = (prior_workers or {}).get(uuid, [])
                known = known[0] if len(known) == 1 else None
                if pid in found[uuid]:
                    branch = ("duplicate_known" if known and
                              known == {"pid": pid, "start_ticks": found[uuid][pid]}
                              else "duplicate_unbound")
                    issue = WorkerAnomaly(branch, raw, line, uuid, pid,
                                          {"start_ticks": found[uuid][pid]}, stderr)
                    if branch != "duplicate_known" or pending_retry is not None:
                        raise issue
                    pending_retry = issue
                    continue
                try:
                    start = self.identity(pid, cgroup)
                except Exception as exc:
                    raise WorkerAnomaly("proc_unreadable", raw, line, uuid, pid,
                                        {"error": repr(exc)[:256]}, stderr) from exc
                if start is None:
                    proc = self.proc_root / str(pid)
                    exists = proc.exists()
                    if not exists and known and known["pid"] == pid:
                        branch = "known_proc_missing"
                        state = {"proc_exists": False}
                    elif not exists:
                        branch = "unbound_proc_missing"
                        state = {"proc_exists": False}
                    else:
                        try:
                            groups = proc.joinpath("cgroup").read_text()
                        except OSError as exc:
                            raise WorkerAnomaly("proc_unreadable", raw, line, uuid, pid,
                                                {"error": repr(exc)[:256]}, stderr) from exc
                        state = {"proc_exists": True,
                                 "observed_cgroup_lines": [line[:512]
                                                           for line in groups.splitlines()[:4]]}
                        try:
                            stat = proc.joinpath("stat").read_text()
                            state["observed_start_ticks"] = int(
                                stat.rsplit(")", 1)[1].split()[19])
                        except (OSError, ValueError, IndexError) as exc:
                            state["stat_error"] = repr(exc)[:256]
                        branch = ("foreign_cgroup" if f"0::{cgroup}" not in groups.splitlines()
                                  else "proc_unreadable")
                    issue = WorkerAnomaly(branch, raw, line, uuid, pid,
                                          state, stderr)
                    if branch != "known_proc_missing" or pending_retry is not None:
                        raise issue
                    pending_retry = issue
                    continue
                found[uuid][pid] = start
        workers = {uuid: [{"pid": pid, "start_ticks": start} for pid, start in pids.items()]
                   for uuid, pids in found.items()}
        if pending_retry is not None:
            expected = {uuid: list(rows) for uuid, rows in prior_workers.items()}
            if pending_retry.branch == "known_proc_missing":
                expected[pending_retry.uuid] = []
            if workers != expected:
                raise WorkerAnomaly("worker_map_changed", raw,
                                    proc_state={"observed_workers": workers}, stderr=stderr)
            raise pending_retry
        if prior_workers is not None and workers != prior_workers:
            raise WorkerAnomaly("worker_map_changed", raw,
                                proc_state={"observed_workers": workers}, stderr=stderr)
        return workers, raw

    def stop_exact(self, invocation, cgroup, main, command):
        props = self.properties()
        if (props.get("ActiveState") != "active" or props.get("InvocationID") != invocation
                or props.get("ControlGroup") != cgroup
                or self.main_identity(int(props.get("MainPID", "0")), cgroup, command) != main):
            raise RuntimeError("Owned unit changed before stop")
        self.stop(invocation, cgroup)


class Monitor:
    def __init__(self, system=None, now_ns=time.monotonic_ns):
        self.system = system or System()
        self.now_ns = now_ns
        self.receipts = OUT / "monitor_receipts"
        self.binding = None

    def receipt(self, name):
        path = self.receipts / name
        return json.loads(path.read_text()) if path.exists() else None

    def record(self, name, **fields):
        atomic_new(self.receipts / name, {"unit": UNIT,
            "invocation_id": self.binding[0], "cgroup": self.binding[1],
            "main_pid": self.binding[2][0], "main_start_ticks": self.binding[2][1], **fields})

    def stop(self, reason, now, command):
        if self.receipt("stop.json") is None:
            self.record("stop.json", reason=reason, status="intent", monotonic_ns=now)
        self.system.stop_exact(*self.binding, command)
        self.record("stopped.json", reason=reason, monotonic_ns=now)

    def recover_binding_from_launch(self):
        """First-tick fallback using both archived launch receipts and live identity."""
        inner = json.loads((OUT / "launch.json").read_text())
        outer = json.loads((OUT / "lease_invocation.json").read_text())
        argv = inner.get("argv")
        if (inner.get("returncode") != 0 or not isinstance(argv, list) or
                argv[:3] != ["systemd-run", "--user", f"--unit={UNIT}"] or
                argv[-len(GPU_COMMAND):] != GPU_COMMAND or
                not {"--property=RuntimeMaxSec=1200", "--property=KillMode=control-group",
                     "--property=Restart=no", "--property=MemorySwapMax=0"}.issubset(argv)):
            raise RuntimeError("GPU launch receipt does not bind exact command/unit")
        match = re.fullmatch(
            rf"Running as unit: {re.escape(UNIT)}; invocation ID: ([0-9a-f]{{32}})\n?",
            inner.get("stderr", ""))
        if match is None:
            raise RuntimeError("GPU launch receipt lacks exact InvocationID")
        entry = "grpo_workstation_lab/adapters/learner_bf16_shape_v1.py"
        snapshot = OUT / "code_snapshot" / entry
        if (inner.get("source_sha256", {}).get(entry) != GPU_SOURCE_SHA256 or
                sha(snapshot) != GPU_SOURCE_SHA256):
            raise RuntimeError("GPU launch source snapshot differs")
        outer_argv = ["/home/kd/anaconda3/bin/python",
                      "grpo_workstation_lab/orchestration/lease_run.py",
                      "grpo_workstation_lab/experiments/LEARNERBF16SHAPEV1/launch_manifest.json"]
        if outer.get("returncode") != 0 or outer.get("argv") != outer_argv:
            raise RuntimeError("Outer lease launch receipt differs")
        lease = json.loads(outer["stdout"].strip())
        pid = int(lease["main_pid_at_launch"])
        if (pid <= 1 or lease.get("id") != "LEARNERBF16SHAPEV1" or
                lease.get("unit") != UNIT or lease.get("gpu_uuids") != list(GPU_UUIDS) or
                lease.get("artifact_root") != str(OUT) or
                lease.get("timeout_seconds") != 1200):
            raise RuntimeError("Outer lease identity differs")
        props = self.system.properties()
        uid = os.getuid()
        cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{UNIT}"
        if (props.get("ActiveState") != "active" or
                props.get("InvocationID") != match.group(1) or
                props.get("ControlGroup") != cgroup or
                props.get("MainPID") != str(pid) or props.get("NRestarts") != "0"):
            raise RuntimeError("Live unit differs from both launch receipts")
        main = self.system.main_identity(pid, cgroup, GPU_COMMAND)
        self.binding = (match.group(1), cgroup, main)

    def fail_closed(self, error):
        """Stop only a still-bound live invocation after an unexpected tick error."""
        now = self.now_ns()
        evidence = {"schema_version": 1, "unit": UNIT,
                    "error_type": type(error).__name__,
                    "error_message": str(error)[:2048], "monotonic_ns": now,
                    "binding_at_error": self.binding}
        secondary = []
        def save(name, row):
            try:
                if not (self.receipts / name).exists():
                    atomic_new(self.receipts / name, row)
            except Exception as write_error:
                secondary.append(f"{name} write failed: {write_error!r}")

        def finish():
            for note in secondary:
                error.add_note(note)

        save("monitor_error.json", evidence)
        if self.binding is None:
            try:
                self.recover_binding_from_launch()
            except Exception as identity_error:
                save("identity_unverified.json", {
                    **evidence, "reason": str(identity_error)[:1024],
                    "stop_attempted": False})
                secondary.append(f"owned unit identity unverified: {identity_error!r}")
                finish()
                return
        invocation, cgroup, main = self.binding
        try:
            props = self.system.properties()
            if (props.get("ActiveState") != "active" or
                    props.get("InvocationID") != invocation or
                    props.get("ControlGroup") != cgroup or
                    props.get("MainPID") != str(main[0]) or
                    props.get("NRestarts") != "0" or
                    self.system.main_identity(main[0], cgroup, GPU_COMMAND) != main):
                raise RuntimeError("Live unit identity no longer equals prior binding")
        except Exception as identity_error:
            save("identity_unverified.json", {
                **evidence, "reason": str(identity_error)[:1024],
                "stop_attempted": False})
            secondary.append(f"owned unit identity unverified: {identity_error!r}")
            finish()
            return
        error_path = self.receipts / "monitor_error.json"
        try:
            error_sha = sha(error_path) if error_path.exists() else None
        except Exception as hash_error:
            error_sha = None
            secondary.append(f"monitor_error.json hash failed: {hash_error!r}")
        save("stop.json", {"unit": UNIT, "invocation_id": invocation,
                           "cgroup": cgroup, "main_pid": main[0],
                           "main_start_ticks": main[1],
                           "reason": "unexpected_monitor_exception", "status": "intent",
                           "monotonic_ns": now, "monitor_error_sha256": error_sha})
        try:
            self.system.stop_exact(invocation, cgroup, main, GPU_COMMAND)
        except Exception as stop_error:
            secondary.append(f"exact owned unit stop failed: {stop_error!r}")
        else:
            save("stopped.json", {"unit": UNIT, "invocation_id": invocation,
                                  "cgroup": cgroup, "main_pid": main[0],
                                  "main_start_ticks": main[1],
                                  "reason": "unexpected_monitor_exception",
                                  "monotonic_ns": now})
        finish()

    def verify_live_binding(self):
        if self.binding is None:
            raise RuntimeError("No exact unit binding for worker retry")
        invocation, cgroup, main = self.binding
        props = self.system.properties()
        if (props.get("ActiveState") != "active" or
                props.get("InvocationID") != invocation or
                props.get("ControlGroup") != cgroup or
                props.get("MainPID") != str(main[0]) or
                props.get("NRestarts") != "0" or
                self.system.main_identity(main[0], cgroup, GPU_COMMAND) != main):
            raise RuntimeError("Exact owned unit changed during worker retry")

    def selected_workers_bound(self, cgroup, prior_workers):
        try:
            return self.system.selected_workers(cgroup, prior_workers)[0]
        except WorkerAnomaly as anomaly:
            self.record("worker_anomaly.json", monotonic_ns=self.now_ns(),
                        prior_workers=prior_workers, **anomaly.row())
            if not anomaly.retryable or prior_workers is None:
                raise
            self.verify_live_binding()
            try:
                workers, raw = self.system.selected_workers(cgroup, prior_workers)
            except WorkerAnomaly as retry_error:
                self.record("worker_retry.json", monotonic_ns=self.now_ns(),
                            outcome="anomaly", **retry_error.row())
                raise
            self.verify_live_binding()
            if workers != prior_workers or any(len(workers[uuid]) != 1 for uuid in GPU_UUIDS):
                raise RuntimeError("Worker retry did not reattest all six exact workers")
            self.record("worker_retry.json", monotonic_ns=self.now_ns(),
                        outcome="exact_recovery", raw_stdout=raw,
                        worker_map=workers)
            return workers

    def tick(self):
        manifest, launch, plan = verify_frozen_plan()
        lease_pid = verify_launch_receipts(launch, plan)
        props = self.system.properties()
        if props.get("ActiveState") != "active":
            unit = self.receipt("unit.json")
            worker = self.receipt("workers.json")
            if (props.get("Result") != "success" or props.get("ExecMainStatus") != "0"
                    or props.get("NRestarts") != "0" or unit is None or worker is None
                    or not (OUT / "result.json").exists()
                    or not valid_terminal_result(manifest, unit, worker)):
                raise RuntimeError("Terminal BF16 unit lacks complete bound result")
            return False
        uid = os.getuid()
        cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{UNIT}"
        invocation = props.get("InvocationID")
        if props.get("ControlGroup") != cgroup or not invocation or props.get("NRestarts") != "0":
            raise RuntimeError("Exact unit cgroup/invocation/restart differs")
        main = self.system.main_identity(int(props.get("MainPID", "0")), cgroup, launch["command"])
        if main[0] != lease_pid:
            raise RuntimeError("Live main PID differs from lease")
        binding = (invocation, cgroup, main)
        if self.binding is None:
            self.binding = binding
        if binding != self.binding:
            raise RuntimeError("Exact unit identity changed")
        now = self.now_ns()
        if self.receipt("unit.json") is None:
            self.record("unit.json", manifest_sha256=sha(OUT / "manifest.json"),
                        command_sha256=ids_sha(launch["command"]))
        elif self.receipt("unit.json").get("main_start_ticks") != main[1]:
            raise RuntimeError("Unit receipt belongs to another invocation")
        if self.receipt("stop.json") is not None:
            self.system.stop_exact(*self.binding, launch["command"])
            return False
        start_ns = main[1] * 1_000_000_000 // os.sysconf("SC_CLK_TCK")
        aux_path = OUT / "external_controls_launch.json"
        if aux_path.exists():
            verify_aux_launch(plan)
        elif now - start_ns >= 20 * 1_000_000_000:
            self.stop("external_launch_receipt_missing", now, launch["command"])
            return False
        heartbeat = OUT / "heartbeat.json"
        if heartbeat.exists():
            if time.time() - heartbeat.stat().st_mtime > 15:
                self.stop("telemetry_stale_over_15s", now, launch["command"])
                return False
        elif now - start_ns >= 20 * 1_000_000_000:
            self.stop("telemetry_heartbeat_missing", now, launch["command"])
            return False
        if now - start_ns >= 1200 * 1_000_000_000:
            self.stop("hard_cap_1200s", now, launch["command"])
            return False
        reason = self.system.health(cgroup)
        if reason:
            self.stop(reason, now, launch["command"])
            return False
        free = self.system.free_mib()
        if any(value < 2048 for value in free.values()):
            self.stop("gpu_physical_reserve_below_2gib", now, launch["command"])
            return False
        if (OUT / "result.json").exists():
            unit = self.receipt("unit.json")
            worker = self.receipt("workers.json")
            if worker is None or not valid_terminal_result(manifest, unit, worker):
                self.stop("result_missing_bound_rank_evidence", now, launch["command"])
                return False
            return True
        prior = self.receipt("workers.json")
        worker_map = self.selected_workers_bound(
            cgroup, prior["workers"] if prior is not None else None)
        complete = all(len(worker_map[uuid]) == 1 for uuid in GPU_UUIDS)
        if prior is None and complete:
            self.record("workers.json", workers=worker_map, monotonic_ns=now)
            prior = self.receipt("workers.json")
        elif prior is not None and worker_map != prior["workers"]:
            self.stop("worker_identity_changed", now, launch["command"])
            return False
        if prior is None:
            if now - start_ns >= 600 * 1_000_000_000:
                self.stop("workers_unbound_600s", now, launch["command"])
                return False
            return True
        manifest_sha = sha(OUT / "manifest.json")
        latest = []
        for rank, uuid in enumerate(GPU_UUIDS):
            worker = prior["workers"][uuid][0]
            last_ns = None
            for phase in PHASES:
                row = phase_row(OUT / f"phase_rank_{rank}_{phase}.json", rank,
                                phase, manifest_sha, worker,
                                manifest["variant_id_sha256"], invocation)
                if row is None:
                    break
                if row.get("invocation_id") != invocation or (last_ns is not None and
                       row["monotonic_ns"] < last_ns) or row["monotonic_ns"] > now:
                    raise RuntimeError("Phase order/invocation differs")
                last_ns = row["monotonic_ns"]
            latest.append(last_ns)
        if any(x is None for x in latest):
            if now - start_ns >= 600 * 1_000_000_000:
                self.stop("load_no_progress_600s", now, launch["command"])
                return False
            return True
        for rank, last_ns in enumerate(latest):
            if (OUT / f"phase_rank_{rank}_after_false_B_repeat.json").exists():
                continue
            if now - last_ns >= 120 * 1_000_000_000:
                self.stop(f"rank_{rank}_forward_no_progress_120s", now, launch["command"])
                return False
        return True

    def run(self):
        while True:
            try:
                if not self.tick():
                    return
            except Exception as error:
                self.fail_closed(error)
                raise
            time.sleep(5)


def preflight():
    if Path(sys.executable).resolve() != Path("/usr/bin/python3").resolve():
        raise RuntimeError("Monitor requires /usr/bin/python3")
    verify_frozen_plan()
    subprocess.run(["systemctl", "--user", "show-environment"], check=True,
                   stdout=subprocess.DEVNULL)


def run_live(system=None):
    watcher = Monitor(system=system)
    try:
        preflight()
    except Exception as error:
        watcher.fail_closed(error)
        raise
    watcher.run()


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--preflight"]):
        raise SystemExit("Only --preflight accepted")
    if sys.argv[1:] == ["--preflight"]:
        preflight()
        print("ready: " + UNIT)
    else:
        run_live()
