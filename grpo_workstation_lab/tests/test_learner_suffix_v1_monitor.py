"""CPU-only exact-unit and phase controls for LEARNERSUFFIXV1."""
import json
import os
from pathlib import Path
import sys
import time

import pytest

ORCH = Path(__file__).resolve().parents[1] / "orchestration"
sys.path.insert(0, str(ORCH))
import learner_suffix_v1_monitor as monitor


def test_phase_row_rejects_wrong_worker_and_accepts_hash(tmp_path):
    worker = {"pid": 123, "start_ticks": 456}
    path = tmp_path / "phase.json"
    row = {"schema_version": 1, "experiment_id": "LEARNERSUFFIXV1",
           "rank": 0, "phase": "after_A", "manifest_sha256": "m" * 64,
           "gpu_uuid": monitor.GPU_UUIDS[0], "pid": 123, "start_ticks": 456,
           "variant_id_sha256": "v" * 64, "score_array_sha256": "s" * 64,
           "monotonic_ns": 100}
    monitor.atomic_new(path, row)
    assert monitor.phase_row(path, 0, "after_A", "m" * 64, worker,
                             {"A": "v" * 64}) == row
    with pytest.raises(RuntimeError, match="identity"):
        monitor.phase_row(path, 0, "after_A", "m" * 64,
                          {"pid": 999, "start_ticks": 456}, {"A": "v" * 64})
    with pytest.raises(FileExistsError):
        monitor.atomic_new(path, row)


def test_120s_rule_waits_for_all_after_load_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "external_controls_launch.json").write_text("{}")
    (tmp_path / "heartbeat.json").write_text("{}")
    now = 200_000_000_000
    ticks = 10 * os.sysconf("SC_CLK_TCK")
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}"
    workers = {uuid: [{"pid": 200 + rank, "start_ticks": 1000 + rank}]
               for rank, uuid in enumerate(monitor.GPU_UUIDS)}
    manifest = {"variant_id_sha256": {k: k for k in ("A", "B", "B_repeat", "C")}}
    launch = {"command": ["frozen"]}
    monkeypatch.setattr(monitor, "verify_frozen_plan", lambda: (manifest, launch, {}))
    monkeypatch.setattr(monitor, "verify_launch_receipts", lambda *_: 123)
    monkeypatch.setattr(monitor, "verify_aux_launch", lambda *_: None)

    class FakeSystem:
        stopped = None
        def properties(self):
            return {"ActiveState": "active", "ControlGroup": cgroup,
                    "InvocationID": "fixture", "MainPID": "123", "NRestarts": "0"}
        def main_identity(self, *_):
            return (123, ticks)
        def health(self, *_):
            return None
        def free_mib(self):
            return {i: 4096 for i in range(6)}
        def selected_workers(self, *_):
            return workers
        def stop_exact(self, *args):
            self.stopped = args

    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: now)
    for rank in range(5):
        monitor.atomic_new(tmp_path / f"phase_rank_{rank}_after_load.json", {
            "schema_version": 1, "experiment_id": "LEARNERSUFFIXV1",
            "rank": rank, "phase": "after_load",
            "manifest_sha256": monitor.sha(tmp_path / "manifest.json"),
            "gpu_uuid": monitor.GPU_UUIDS[rank], "pid": 200 + rank,
            "start_ticks": 1000 + rank, "variant_id_sha256": None,
            "score_array_sha256": None, "monotonic_ns": 50_000_000_000,
            "invocation_id": "fixture"})
    assert watcher.tick() is True  # rank 5 has not completed load; 120s rule is not armed
    monitor.atomic_new(tmp_path / "phase_rank_5_after_load.json", {
        "schema_version": 1, "experiment_id": "LEARNERSUFFIXV1", "rank": 5,
        "phase": "after_load", "manifest_sha256": monitor.sha(tmp_path / "manifest.json"),
        "gpu_uuid": monitor.GPU_UUIDS[5], "pid": 205, "start_ticks": 1005,
        "variant_id_sha256": None, "score_array_sha256": None,
        "monotonic_ns": 50_000_000_000, "invocation_id": "fixture"})
    assert watcher.tick() is False
    assert watcher.receipt("stop.json")["reason"] == "rank_0_forward_no_progress_120s"
    assert system.stopped is not None


@pytest.mark.parametrize("failure", ["malformed_phase", "nvidia_smi", "source_control"])
def test_unexpected_active_failure_stops_only_bound_unit(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "external_controls_launch.json").write_text("{}")
    (tmp_path / "heartbeat.json").write_text("{}")
    now = 200_000_000_000
    ticks = 10 * os.sysconf("SC_CLK_TCK")
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}"
    binding = ("fixture", cgroup, (123, ticks))
    workers = {uuid: [{"pid": 200 + rank, "start_ticks": 1000 + rank}]
               for rank, uuid in enumerate(monitor.GPU_UUIDS)}
    manifest = {"variant_id_sha256": {k: k for k in ("A", "B", "B_repeat", "C")}}
    launch = {"command": monitor.GPU_COMMAND}
    def frozen():
        if failure == "source_control":
            raise RuntimeError("Frozen source/control bytes differ")
        return manifest, launch, {}
    monkeypatch.setattr(monitor, "verify_frozen_plan", frozen)
    monkeypatch.setattr(monitor, "verify_launch_receipts", lambda *_: 123)
    monkeypatch.setattr(monitor, "verify_aux_launch", lambda *_: None)

    class FakeSystem:
        stopped = None
        def properties(self):
            return {"ActiveState": "active", "ControlGroup": cgroup,
                    "InvocationID": "fixture", "MainPID": "123", "NRestarts": "0"}
        def main_identity(self, pid, group, command):
            assert (pid, group, command) == (123, cgroup, monitor.GPU_COMMAND)
            return (123, ticks)
        def health(self, *_):
            return None
        def free_mib(self):
            return {i: 4096 for i in range(6)}
        def selected_workers(self, *_):
            if failure == "nvidia_smi":
                raise RuntimeError("nvidia-smi failed")
            return workers
        def stop_exact(self, *args):
            assert args == (*binding, monitor.GPU_COMMAND)
            self.stopped = args

    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: now)
    watcher.binding = binding
    monitor.atomic_new(tmp_path / "monitor_receipts/unit.json", {
        "unit": monitor.UNIT, "invocation_id": "fixture", "cgroup": cgroup,
        "main_pid": 123, "main_start_ticks": ticks})
    monitor.atomic_new(tmp_path / "monitor_receipts/workers.json", {
        "unit": monitor.UNIT, "invocation_id": "fixture", "cgroup": cgroup,
        "main_pid": 123, "main_start_ticks": ticks, "workers": workers})
    if failure == "malformed_phase":
        monitor.atomic_new(tmp_path / "phase_rank_0_after_load.json", {
            "schema_version": 1, "experiment_id": "LEARNERSUFFIXV1",
            "rank": 0, "phase": "after_load", "pid": 999,
            "start_ticks": 1000, "invocation_id": "fixture",
            "gpu_uuid": monitor.GPU_UUIDS[0],
            "manifest_sha256": monitor.sha(tmp_path / "manifest.json"),
            "variant_id_sha256": None, "score_array_sha256": None,
            "monotonic_ns": 50_000_000_000})
    with pytest.raises(RuntimeError):
        watcher.run()
    error = watcher.receipt("monitor_error.json")
    assert error["error_type"] == "RuntimeError"
    assert watcher.receipt("stop.json")["status"] == "intent"
    assert watcher.receipt("stopped.json")["reason"] == "unexpected_monitor_exception"
    assert watcher.receipt("identity_unverified.json") is None
    assert system.stopped == (*binding, monitor.GPU_COMMAND)


def test_inactive_terminal_exception_never_stops_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    monkeypatch.setattr(monitor, "verify_frozen_plan",
                        lambda: (_ for _ in ()).throw(RuntimeError("terminal receipt corrupt")))
    class FakeSystem:
        stopped = False
        def properties(self):
            return {"ActiveState": "inactive", "InvocationID": "fixture",
                    "ControlGroup": "/old", "MainPID": "0", "NRestarts": "0"}
        def main_identity(self, *_):
            raise AssertionError("inactive identity must not be resolved")
        def stop_exact(self, *_):
            self.stopped = True
    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: 200_000_000_000)
    watcher.binding = ("fixture", "/old", (123, 100))
    with pytest.raises(RuntimeError, match="terminal receipt corrupt"):
        watcher.run()
    assert watcher.receipt("monitor_error.json") is not None
    assert watcher.receipt("identity_unverified.json")["stop_attempted"] is False
    assert watcher.receipt("stop.json") is None
    assert system.stopped is False


def test_active_replacement_invocation_is_left_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    monkeypatch.setattr(monitor, "verify_frozen_plan",
                        lambda: (_ for _ in ()).throw(RuntimeError("source changed")))
    class FakeSystem:
        stopped = False
        def properties(self):
            return {"ActiveState": "active", "InvocationID": "replacement",
                    "ControlGroup": "/replacement", "MainPID": "999", "NRestarts": "0"}
        def main_identity(self, *_):
            raise AssertionError("replacement must not be inspected as owned")
        def stop_exact(self, *_):
            self.stopped = True
    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: 200_000_000_000)
    watcher.binding = ("original", "/original", (123, 100))
    with pytest.raises(RuntimeError, match="source changed"):
        watcher.run()
    assert watcher.receipt("monitor_error.json") is not None
    assert watcher.receipt("identity_unverified.json")["stop_attempted"] is False
    assert watcher.receipt("stop.json") is None and system.stopped is False


def test_first_tick_exception_recovers_only_exact_launch_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    monkeypatch.setattr(monitor, "verify_frozen_plan",
                        lambda: (_ for _ in ()).throw(RuntimeError("source changed")))
    entry = "grpo_workstation_lab/adapters/learner_suffix_discriminator_v1.py"
    snapshot = tmp_path / "code_snapshot" / entry
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes((monitor.ROOT / entry).read_bytes())
    invocation = "a" * 32
    inner = {"returncode": 0,
             "argv": ["systemd-run", "--user", f"--unit={monitor.UNIT}",
                      "--property=RuntimeMaxSec=1800",
                      "--property=KillMode=control-group", "--property=Restart=no",
                      "--property=MemorySwapMax=0", *monitor.GPU_COMMAND],
             "stderr": f"Running as unit: {monitor.UNIT}; invocation ID: {invocation}\n",
             "source_sha256": {entry: monitor.sha(snapshot)}}
    outer = {"returncode": 0,
             "argv": ["/home/kd/anaconda3/bin/python",
                      "grpo_workstation_lab/orchestration/lease_run.py",
                      "grpo_workstation_lab/experiments/LEARNERSUFFIXV1/launch_manifest.json"],
             "stdout": json.dumps({"main_pid_at_launch": 123, "id": "LEARNERSUFFIXV1",
                                   "unit": monitor.UNIT, "gpu_uuids": list(monitor.GPU_UUIDS),
                                   "artifact_root": str(tmp_path), "timeout_seconds": 1800})}
    (tmp_path / "launch.json").write_text(json.dumps(inner))
    (tmp_path / "lease_invocation.json").write_text(json.dumps(outer))
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}"
    class FakeSystem:
        stopped = False
        def properties(self):
            return {"ActiveState": "active", "InvocationID": invocation,
                    "ControlGroup": cgroup, "MainPID": "123", "NRestarts": "0"}
        def main_identity(self, pid, group, command):
            assert (pid, group, command) == (123, cgroup, monitor.GPU_COMMAND)
            return (123, 500)
        def stop_exact(self, *args):
            assert args == (invocation, cgroup, (123, 500), monitor.GPU_COMMAND)
            self.stopped = True
    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: 200_000_000_000)
    with pytest.raises(RuntimeError, match="source changed"):
        watcher.run()
    assert system.stopped is True
    assert watcher.receipt("stop.json")["status"] == "intent"
    assert watcher.receipt("identity_unverified.json") is None
    assert watcher.receipt("monitor_error.json")["binding_at_error"] is None


def test_first_tick_mismatched_launch_receipt_never_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    monkeypatch.setattr(monitor, "verify_frozen_plan",
                        lambda: (_ for _ in ()).throw(RuntimeError("source changed")))
    class FakeSystem:
        stopped = False
        def properties(self):
            raise AssertionError("No trusted launch receipt; live unit should not be queried")
        def stop_exact(self, *_):
            self.stopped = True
    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: 200_000_000_000)
    with pytest.raises(RuntimeError, match="source changed"):
        watcher.run()
    assert watcher.receipt("identity_unverified.json")["stop_attempted"] is False
    assert watcher.receipt("stop.json") is None and system.stopped is False


def test_live_preflight_exception_stops_still_bound_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}"
    binding = ("fixture", cgroup, (123, 500))
    class FakeSystem:
        stopped = False
        def properties(self):
            return {"ActiveState": "active", "InvocationID": "fixture",
                    "ControlGroup": cgroup, "MainPID": "123", "NRestarts": "0"}
        def main_identity(self, pid, group, command):
            assert (pid, group, command) == (123, cgroup, monitor.GPU_COMMAND)
            return (123, 500)
        def stop_exact(self, *args):
            assert args == (*binding, monitor.GPU_COMMAND)
            self.stopped = True
    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: 200_000_000_000)
    watcher.binding = binding
    monkeypatch.setattr(monitor, "Monitor", lambda system=None: watcher)
    monkeypatch.setattr(monitor, "preflight",
                        lambda: (_ for _ in ()).throw(RuntimeError("source/control mismatch")))
    with pytest.raises(RuntimeError, match="source/control mismatch"):
        monitor.run_live(system=system)
    assert system.stopped is True
    assert watcher.receipt("monitor_error.json")["error_message"] == "source/control mismatch"
    assert watcher.receipt("stop.json")["status"] == "intent"


@pytest.mark.parametrize("failed_receipt", ["monitor_error.json", "stop.json", "all"])
def test_receipt_write_failure_still_stops_exact_unit(tmp_path, monkeypatch, failed_receipt):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    monkeypatch.setattr(monitor, "verify_frozen_plan",
                        lambda: (_ for _ in ()).throw(RuntimeError("primary tick error")))
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}"
    binding = ("fixture", cgroup, (123, 500))
    class FakeSystem:
        stopped = False
        def properties(self):
            return {"ActiveState": "active", "InvocationID": "fixture",
                    "ControlGroup": cgroup, "MainPID": "123", "NRestarts": "0"}
        def main_identity(self, pid, group, command):
            assert (pid, group, command) == (123, cgroup, monitor.GPU_COMMAND)
            return (123, 500)
        def stop_exact(self, *args):
            assert args == (*binding, monitor.GPU_COMMAND)
            self.stopped = True
    real_atomic_new = monitor.atomic_new
    def disk_full(path, row):
        if path.name == failed_receipt or failed_receipt == "all":
            raise OSError(28, "No space left on device")
        return real_atomic_new(path, row)
    monkeypatch.setattr(monitor, "atomic_new", disk_full)
    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: 200_000_000_000)
    watcher.binding = binding
    with pytest.raises(RuntimeError, match="primary tick error") as caught:
        watcher.run()
    assert system.stopped is True
    if failed_receipt == "all":
        assert not watcher.receipts.exists() or not list(watcher.receipts.iterdir())
    else:
        assert watcher.receipt(failed_receipt) is None
        assert watcher.receipt("stopped.json")["reason"] == "unexpected_monitor_exception"
    assert any("No space left" in note
               for note in caught.value.__notes__)


def test_exact_stop_failure_keeps_primary_and_secondary_error(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    monkeypatch.setattr(monitor, "verify_frozen_plan",
                        lambda: (_ for _ in ()).throw(RuntimeError("primary tick error")))
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}"
    binding = ("fixture", cgroup, (123, 500))
    class FakeSystem:
        stop_attempts = 0
        def properties(self):
            return {"ActiveState": "active", "InvocationID": "fixture",
                    "ControlGroup": cgroup, "MainPID": "123", "NRestarts": "0"}
        def main_identity(self, pid, group, command):
            assert (pid, group, command) == (123, cgroup, monitor.GPU_COMMAND)
            return (123, 500)
        def stop_exact(self, *args):
            assert args == (*binding, monitor.GPU_COMMAND)
            self.stop_attempts += 1
            raise RuntimeError("systemctl stop failed")
    system = FakeSystem()
    watcher = monitor.Monitor(system=system, now_ns=lambda: 200_000_000_000)
    watcher.binding = binding
    with pytest.raises(RuntimeError, match="primary tick error") as caught:
        watcher.run()
    assert system.stop_attempts == 1
    assert watcher.receipt("stop.json")["status"] == "intent"
    assert watcher.receipt("stopped.json") is None
    assert any("systemctl stop failed" in note for note in caught.value.__notes__)
