"""CPU checks for the exact update unit and real phase progress markers."""

import json
import os
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "orchestration"))
import ckptupdate0_stall_monitor_v1 as probe


CGROUP = (f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/"
          f"app.slice/{probe.UNIT}")


class FakeSystem:
    def __init__(self):
        self.main_binding = None
        self.stops = []
        self.signals = []

    def properties(self):
        return {"ActiveState": "active", "ControlGroup": CGROUP,
                "InvocationID": "owned-invocation", "MainPID": "4100"}

    def main_identity(self, pid, cgroup):
        assert pid == 4100 and cgroup == CGROUP
        return (pid, 123)

    def identity(self, pid, cgroup):
        assert cgroup == CGROUP
        return pid - 5000 + 10 if 5000 <= pid < 5006 else None

    def health(self, cgroup):
        return None

    def signal(self, pid, start_ticks, cgroup):
        assert self.identity(pid, cgroup) == start_ticks
        self.signals.append(pid)

    def stop(self, invocation, cgroup):
        assert invocation == "owned-invocation" and cgroup == CGROUP
        self.stops.append(True)


def traces(root):
    for rank in range(6):
        rows = [{"rank": rank, "event": "stack_signal_ready", "signal": "SIGUSR1",
                 "pid": 5000 + rank, "monotonic_ns": 500_000_000},
                {"rank": rank, "event": "enter", "layer": 0,
                 "boundary": "layer_prepend", "monotonic_ns": 1_000_000_000}]
        (root / f"trace_rank_{rank}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_exact_unit_and_manifest_command():
    assert probe.UNIT == "grpo-lab-q0a1025ckptupdate0.service"
    assert probe.COMMAND[8] == str(LAB / "adapters/qat_attention_1025_ckpt_update_probe_v1.py")
    assert probe.COMMAND[-1] == str(probe.ARTIFACT_ROOT)
    manifest = json.loads((probe.ARTIFACT_ROOT / "manifest.json").read_text())
    assert manifest["command"] == probe.COMMAND
    with pytest.raises(RuntimeError, match="artifact root"):
        probe.assert_launch(Path("/tmp/unrelated"))


def test_phase_progress_resets_clock_but_120_second_stop_remains(tmp_path, monkeypatch):
    traces(tmp_path)
    for rank in range(6):
        with (tmp_path / f"trace_rank_{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps({"rank": rank, "boundary": "backward_progress",
                                     "event": "adamw_scheduler_step_complete",
                                     "monotonic_ns": 100_000_000_000}) + "\n")
    monkeypatch.setattr(probe, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(probe, "assert_launch", lambda _: "exact-command-sha")
    monkeypatch.setattr(os, "sysconf", lambda _: 100)
    system = FakeSystem()
    monitor = probe.Monitor(system, lambda: 122_000_000_000)
    assert monitor.tick()
    assert not system.stops
    monitor.now_ns = lambda: 221_000_000_000
    assert not monitor.tick()
    assert monitor.receipt("stop.json")["reason"] == "rank_0_no_progress_120s"
    assert len(system.stops) == 1


def test_update_exception_receipt_stops_owned_unit(tmp_path, monkeypatch):
    traces(tmp_path)
    (tmp_path / "update_exception_rank_2.json").write_text(json.dumps({
        "rank": 2, "phase": "optimizer_export_resume"}))
    monkeypatch.setattr(probe, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(probe, "assert_launch", lambda _: "exact-command-sha")
    monkeypatch.setattr(os, "sysconf", lambda _: 100)
    system = FakeSystem()
    monitor = probe.Monitor(system, lambda: 2_000_000_000)
    assert not monitor.tick()
    assert monitor.receipt("stop.json")["reason"] == "rank_exception_receipt"
    assert len(system.stops) == 1
