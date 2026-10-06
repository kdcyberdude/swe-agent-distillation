#!/usr/bin/python3
"""Exact-unit, six-worker monitor for the bounded learner suffix diagnostic."""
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
OUT = LAB / "experiments/LEARNERSUFFIXV1"
UNIT = "grpo-lab-learnersuffixv1.service"
PHASES = ("after_load", "after_A", "after_B", "after_B_repeat", "after_C")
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
               str(LAB / "adapters/learner_suffix_discriminator_v1.py")]
GPU_SOURCE_SHA256 = "69782a757bab034c709209850baf39dacfb2f952b44bb14ef80a1a8e8fd157ab"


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
    suffix = f"grpo-lab-learnersuffixv1-{kind}.service"
    log = OUT / f"{kind}_unit.log"
    program = (["/usr/bin/python3", str(LAB / "orchestration/learner_suffix_v1_monitor.py")]
               if kind == "monitor" else
               ["/home/kd/anaconda3/bin/python", str(LAB / "orchestration/sample_resource.py"),
                "LEARNERSUFFIXV1", "--interval-seconds", "5"])
    return ["systemd-run", "--user", f"--unit={suffix}",
            "--property=RuntimeMaxSec=1800", "--property=Restart=no",
            "--property=CPUQuota=100%", "--property=MemoryMax=1073741824",
            f"--property=StandardOutput=append:{log}",
            f"--property=StandardError=append:{log}", *program]


def verify_frozen_plan():
    manifest = json.loads((OUT / "manifest.json").read_text())
    launch = json.loads((OUT / "launch_manifest.json").read_text())
    plan = json.loads((OUT / "external_controls_plan.json").read_text())
    if (manifest.get("id") != "LEARNERSUFFIXV1" or launch.get("id") != manifest["id"]
            or launch.get("command") != manifest["command"]
            or launch.get("command") != GPU_COMMAND
            or launch.get("controlled_manifest_sha256") != sha(OUT / "manifest.json")
            or launch.get("resource_request", {}).get("gpu_uuids") != list(GPU_UUIDS)
            or plan.get("manifest_sha256") != sha(OUT / "manifest.json")
            or plan.get("launch_manifest_sha256") != sha(OUT / "launch_manifest.json")
            or plan.get("monitor_source_sha256") != sha(__file__)
            or plan.get("monitor_test_sha256") != sha(LAB / "tests/test_learner_suffix_v1_monitor.py")
            or plan.get("lease_source_sha256") != sha(LAB / "orchestration/lease_run.py")
            or plan.get("telemetry_source_sha256") != sha(LAB / "orchestration/sample_resource.py")
            or plan.get("gpu_systemd_command") != expected_gpu_command(launch)
            or plan.get("monitor_command") != expected_aux_command("monitor")
            or plan.get("telemetry_command") != expected_aux_command("telemetry")
            or plan.get("gpu_lease_command") != ["/home/kd/anaconda3/bin/python",
                "grpo_workstation_lab/orchestration/lease_run.py",
                "grpo_workstation_lab/experiments/LEARNERSUFFIXV1/launch_manifest.json"]
            or plan.get("sample_interval_seconds") != 5
            or plan.get("load_no_progress_seconds") != 600
            or plan.get("forward_no_progress_seconds") != 120
            or plan.get("hard_cap_seconds") != 1800):
        raise RuntimeError("Frozen suffix launch/control bytes differ")
    source = Path(launch["command"][-1])
    if (source != LAB / "adapters/learner_suffix_discriminator_v1.py"
            or manifest["source_sha256"][str(source.relative_to(ROOT))] != sha(source)):
        raise RuntimeError("Frozen suffix entry source differs")
    for name, expected in manifest["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Frozen suffix source changed: {name}")
    return manifest, launch, plan


def verify_launch_receipts(launch, plan):
    inner = json.loads((OUT / "launch.json").read_text())
    outer = json.loads((OUT / "lease_invocation.json").read_text())
    if inner.get("returncode") != 0 or inner.get("argv") != plan["gpu_systemd_command"]:
        raise RuntimeError("Resolved GPU launch differs")
    pins = inner.get("source_sha256", {})
    for path in (OUT / "launch_manifest.json", LAB / "adapters/learner_suffix_discriminator_v1.py"):
        if pins.get(str(path.relative_to(ROOT))) != sha(path):
            raise RuntimeError("GPU source snapshot differs")
    if outer.get("returncode") != 0 or outer.get("argv") != plan["gpu_lease_command"]:
        raise RuntimeError("Outer lease invocation differs")
    try:
        lease = json.loads(outer["stdout"].strip())
        pid = int(lease["main_pid_at_launch"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError("Outer lease stdout malformed") from error
    if (lease.get("id") != "LEARNERSUFFIXV1" or lease.get("unit") != UNIT
            or lease.get("gpu_uuids") != list(GPU_UUIDS)
            or lease.get("artifact_root") != str(OUT)
            or lease.get("timeout_seconds") != 1800 or pid <= 1):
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


def phase_row(path, rank, phase, manifest_sha, worker, variant_hashes):
    try:
        row = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise RuntimeError("Malformed phase receipt") from error
    expected_variant = None if phase == "after_load" else variant_hashes[phase[6:]]
    if (row.get("schema_version") != 1 or row.get("experiment_id") != "LEARNERSUFFIXV1"
            or row.get("rank") != rank or row.get("phase") != phase
            or row.get("manifest_sha256") != manifest_sha
            or row.get("gpu_uuid") != GPU_UUIDS[rank]
            or row.get("pid") != worker["pid"]
            or row.get("start_ticks") != worker["start_ticks"]
            or row.get("variant_id_sha256") != expected_variant
            or (phase == "after_load") != (row.get("score_array_sha256") is None)
            or not isinstance(row.get("monotonic_ns"), int)
            or row["monotonic_ns"] <= 0):
        raise RuntimeError("Phase receipt identity/hash differs")
    return row


def valid_terminal_result(manifest, unit, worker_receipt):
    try:
        result = json.loads((OUT / "result.json").read_text())
        reports = []
        for rank in range(6):
            path = OUT / f"rank_{rank}.json"
            row = json.loads(path.read_text())
            worker = worker_receipt["workers"][GPU_UUIDS[rank]][0]
            if (row.get("id") != "LEARNERSUFFIXV1" or row.get("rank") != rank
                    or row.get("manifest_sha256") != sha(OUT / "manifest.json")
                    or row.get("rank_identity", {}).get("gpu_uuid") != GPU_UUIDS[rank]
                    or row.get("optimizer_step") is not False
                    or row.get("qualified_for_optimizer") is not False
                    or set(row.get("scores", {})) != {"A", "B", "B_repeat", "C"}
                    or any(len(v) != 92 or not all(math.isfinite(x) for x in v)
                           for v in row["scores"].values())
                    or any(ids_sha(v) != row["score_array_sha256"].get(k)
                           for k, v in row["scores"].items())
                    or row.get("variant_id_sha256") != manifest["variant_id_sha256"]
                    or set(row.get("variant_ids", {})) != {"A", "B", "B_repeat", "C"}
                    or any(ids_sha(v) != manifest["variant_id_sha256"][k]
                           for k, v in row.get("variant_ids", {}).items())
                    or row.get("comparison", {}).get("branch") not in
                       {"repeat_unstable", "original_suffix_not_reproduced",
                        "future_values_affect_shared_scores", "length_or_dispatch_candidate"}):
                return False
            for variant in ("A", "B", "B_repeat", "C"):
                kinds = row.get("mask_rows", {}).get(variant, {})
                if set(kinds) != {"sliding_attention", "full_attention"}:
                    return False
                for kind, rows in kinds.items():
                    if len(rows) != 92:
                        return False
                    for j, mask in enumerate(rows):
                        if (mask.get("query_position") != 1301 + j
                                or mask.get("future_allowed_count") != 0
                                or mask.get("row_sha256_kind") not in
                                ({"observed_tensor_row"} if kind == "sliding_attention" else
                                 {"observed_tensor_row", "inferred_from_observed_is_causal_not_tensor"})):
                            return False
            prior_ns = 0
            for phase in PHASES:
                marker = phase_row(OUT / f"phase_rank_{rank}_{phase}.json", rank,
                                   phase, sha(OUT / "manifest.json"), worker,
                                   manifest["variant_id_sha256"])
                if (marker is None or marker.get("invocation_id") != unit["invocation_id"]
                        or marker["monotonic_ns"] < prior_ns
                        or (phase != "after_load" and marker["score_array_sha256"] !=
                            row["score_array_sha256"][phase[6:]])):
                    return False
                prior_ns = marker["monotonic_ns"]
            reports.append({"rank": rank, "report_sha256": sha(path),
                            "branch": row["comparison"]["branch"]})
        return (result.get("id") == "LEARNERSUFFIXV1"
                and result.get("manifest_sha256") == sha(OUT / "manifest.json")
                and result.get("ranks") == reports
                and result.get("optimizer_step") is False
                and result.get("qualified_for_optimizer") is False
                and result.get("v3_parity_gate") == "still_failed_unchanged"
                and worker_receipt.get("invocation_id") == unit["invocation_id"]
                and worker_receipt.get("main_pid") == unit["main_pid"]
                and worker_receipt.get("main_start_ticks") == unit["main_start_ticks"]
                and worker_receipt.get("cgroup") == unit["cgroup"])
    except (OSError, ValueError, TypeError, KeyError):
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

    def selected_workers(self, cgroup):
        raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                       "--format=csv,noheader"], text=True, timeout=3)
        found = {uuid: {} for uuid in GPU_UUIDS}
        for line in raw.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) != 2:
                raise RuntimeError("Malformed GPU process reading")
            uuid, pid_text = fields
            if uuid in found:
                pid = int(pid_text)
                start = self.identity(pid, cgroup)
                if pid <= 1 or start is None or pid in found[uuid]:
                    raise RuntimeError("Unowned/duplicate selected GPU process")
                found[uuid][pid] = start
        return {uuid: [{"pid": pid, "start_ticks": start} for pid, start in pids.items()]
                for uuid, pids in found.items()}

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
                not {"--property=RuntimeMaxSec=1800", "--property=KillMode=control-group",
                     "--property=Restart=no", "--property=MemorySwapMax=0"}.issubset(argv)):
            raise RuntimeError("GPU launch receipt does not bind exact command/unit")
        match = re.fullmatch(
            rf"Running as unit: {re.escape(UNIT)}; invocation ID: ([0-9a-f]{{32}})\n?",
            inner.get("stderr", ""))
        if match is None:
            raise RuntimeError("GPU launch receipt lacks exact InvocationID")
        entry = "grpo_workstation_lab/adapters/learner_suffix_discriminator_v1.py"
        snapshot = OUT / "code_snapshot" / entry
        if (inner.get("source_sha256", {}).get(entry) != GPU_SOURCE_SHA256 or
                sha(snapshot) != GPU_SOURCE_SHA256):
            raise RuntimeError("GPU launch source snapshot differs")
        outer_argv = ["/home/kd/anaconda3/bin/python",
                      "grpo_workstation_lab/orchestration/lease_run.py",
                      "grpo_workstation_lab/experiments/LEARNERSUFFIXV1/launch_manifest.json"]
        if outer.get("returncode") != 0 or outer.get("argv") != outer_argv:
            raise RuntimeError("Outer lease launch receipt differs")
        lease = json.loads(outer["stdout"].strip())
        pid = int(lease["main_pid_at_launch"])
        if (pid <= 1 or lease.get("id") != "LEARNERSUFFIXV1" or
                lease.get("unit") != UNIT or lease.get("gpu_uuids") != list(GPU_UUIDS) or
                lease.get("artifact_root") != str(OUT) or
                lease.get("timeout_seconds") != 1800):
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
                raise RuntimeError("Terminal suffix unit lacks complete bound result")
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
        if now - start_ns >= 1800 * 1_000_000_000:
            self.stop("hard_cap_1800s", now, launch["command"])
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
        worker_map = self.system.selected_workers(cgroup)
        complete = all(len(worker_map[uuid]) == 1 for uuid in GPU_UUIDS)
        prior = self.receipt("workers.json")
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
                                phase, manifest_sha, worker, manifest["variant_id_sha256"])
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
            if (OUT / f"phase_rank_{rank}_after_C.json").exists():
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
