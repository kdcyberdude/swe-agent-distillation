"""CPU-only exact-unit and rank-local stall checks."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "orchestration"))
import ckptback0_stall_monitor_v1 as probe


CGROUP = (f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/"
          f"app.slice/{probe.UNIT}")


class FakeSystem:
    def __init__(self):
        self.invocation = "owned-invocation"
        self.pid = 4100
        self.main_binding = None
        self.live = {5000 + rank: 10 + rank for rank in range(6)}
        self.signals = []
        self.stops = []

    def properties(self):
        return {"ActiveState": "active", "ControlGroup": CGROUP,
                "InvocationID": self.invocation, "MainPID": str(self.pid)}

    def main_identity(self, pid, cgroup):
        assert cgroup == CGROUP
        assert pid == self.pid
        return (pid, 123)

    def identity(self, pid, cgroup):
        assert cgroup == CGROUP
        return self.live.get(pid)

    def health(self, cgroup):
        return None

    def signal(self, pid, start_ticks, cgroup):
        assert self.identity(pid, cgroup) == start_ticks
        self.signals.append(pid)

    def stop(self, invocation, cgroup):
        assert invocation == self.invocation and cgroup == CGROUP
        self.stops.append((invocation, cgroup))


def write_traces(root):
    for rank in range(6):
        rows = [{"rank": rank, "event": "stack_signal_ready", "signal": "SIGUSR1",
                 "pid": 5000 + rank, "monotonic_ns": 500_000_000},
                {"rank": rank, "event": "enter", "layer": 0,
                 "boundary": "layer_prepend", "monotonic_ns": 1_000_000_000}]
        (root / f"trace_rank_{rank}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def monitor_at(monkeypatch, tmp_path, system, now):
    monkeypatch.setattr(probe, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(probe, "assert_launch", lambda root: "exact-command-sha")
    monkeypatch.setattr(os, "sysconf", lambda _: 100)
    return probe.Monitor(system, lambda: now)


def test_exact_manifest_and_artifact_binding(tmp_path, monkeypatch):
    assert probe.UNIT == "grpo-lab-q0a1025ckptback0.service"
    assert probe.ARTIFACT_ROOT == LAB / "experiments/Q0A1025CKPTBACK0"
    assert probe.COMMAND[8] == str(LAB / "adapters/qat_attention_1025_ckpt_back_probe_v1.py")
    assert probe.COMMAND[-1] == str(probe.ARTIFACT_ROOT)
    with pytest.raises(RuntimeError, match="artifact root"):
        probe.assert_launch(tmp_path)
    monkeypatch.setattr(sys, "argv", ["monitor", "--unit", "gemma-swe-task-atlas.service"])
    with pytest.raises(SystemExit):
        probe.main()


def test_launch_requires_exact_command_unit_and_safeguards(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "ARTIFACT_ROOT", tmp_path)
    command = probe.COMMAND[:-1] + [str(tmp_path)]
    monkeypatch.setattr(probe, "COMMAND", command)
    manifest = {"id": "Q0A1025CKPTBACK0", "command": command,
                "resource_request": {"artifact_root": str(tmp_path)},
                "external_controls_required": {"expected_unit": probe.UNIT}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    argv = ["systemd-run", "--user", f"--unit={probe.UNIT}",
            "--property=RuntimeMaxSec=900", "--property=Restart=no",
            "--property=KillMode=control-group",
            "--property=MemorySwapMax=0",
            f"--property=StandardOutput=append:{tmp_path / 'unit.log'}", *command]
    (tmp_path / "launch.json").write_text(json.dumps({"returncode": 0, "argv": argv}))
    assert len(probe.assert_launch(tmp_path)) == 64
    argv[2] = "--unit=unrelated.service"
    (tmp_path / "launch.json").write_text(json.dumps({"returncode": 0, "argv": argv}))
    with pytest.raises(RuntimeError, match="launch command"):
        probe.assert_launch(tmp_path)


def test_120_second_rank_local_stop_and_one_shot_stack(tmp_path, monkeypatch):
    system = FakeSystem()
    write_traces(tmp_path)
    monitor = monitor_at(monkeypatch, tmp_path, system, 32_000_000_000)
    assert monitor.tick()
    assert system.signals == list(range(5000, 5006))
    assert monitor.receipt("signal_rank_0.json")["command_sha256"] == "exact-command-sha"
    (tmp_path / "stack_rank_0.txt").write_text("Python frame\n")
    assert monitor.tick()
    assert monitor.receipt("dump_rank_0.json")["bytes"] > 0
    assert len(system.signals) == 6
    # One rank progresses; another remains stalled beyond its own 120-second bound.
    with (tmp_path / "trace_rank_0.jsonl").open("a") as output:
        output.write(json.dumps({"rank": 0, "event": "enter", "layer": 8,
                                 "boundary": "attention", "monotonic_ns": 110_000_000_000}) + "\n")
    monitor.now_ns = lambda: 122_000_000_000
    assert not monitor.tick()
    assert len(system.stops) == 1
    assert "rank_1_no_progress_120s" == monitor.receipt("stop.json")["reason"]
    assert not monitor.tick()
    assert len(system.stops) == 1


def test_real_backward_markers_reset_only_their_rank_clock(tmp_path, monkeypatch):
    system = FakeSystem()
    write_traces(tmp_path)
    for rank in range(6):
        with (tmp_path / f"trace_rank_{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps({"rank": rank, "boundary": "backward_progress",
                                     "event": "lora_B_gradient", "parameter": "q_proj.lora_B.weight",
                                     "monotonic_ns": 100_000_000_000}) + "\n")
    monitor = monitor_at(monkeypatch, tmp_path, system, 122_000_000_000)
    assert monitor.tick()
    assert not system.stops
    # The frozen 120-second rule still stops when gradient/recompute progress ends.
    monitor.now_ns = lambda: 221_000_000_000
    assert not monitor.tick()
    assert monitor.receipt("stop.json")["reason"] == "rank_0_no_progress_120s"
    assert len(system.stops) == 1


def test_exception_receipt_before_owned_stop(tmp_path, monkeypatch):
    system = FakeSystem()
    write_traces(tmp_path)
    (tmp_path / "forward_exception_rank_2.json").write_text(json.dumps({"rank": 2, "phase": "forward"}))
    monitor = monitor_at(monkeypatch, tmp_path, system, 2_000_000_000)
    assert not monitor.tick()
    receipt = monitor.receipt("exception_forward_exception_rank_2.json")
    assert receipt["phase"] == "forward"
    assert receipt["main_pid"] == 4100
    assert monitor.receipt("stop.json")["reason"] == "rank_exception_receipt"
    assert len(system.stops) == 1


def test_main_pid_or_invocation_change_refuses_control(tmp_path, monkeypatch):
    system = FakeSystem()
    write_traces(tmp_path)
    monitor = monitor_at(monkeypatch, tmp_path, system, 2_000_000_000)
    assert monitor.tick()
    system.pid = 4101
    with pytest.raises(RuntimeError, match="main PID|Main PID"):
        monitor.tick()
    assert not system.stops and not system.signals
    system.pid = 4100
    system.invocation = "replacement"
    with pytest.raises(RuntimeError, match="invocation"):
        monitor.tick()
    assert not system.stops and not system.signals


def test_system_stop_rechecks_main_pid_and_invocation(monkeypatch):
    system = probe.System()
    system.main_binding = (4100, 123)
    monkeypatch.setattr(system, "properties", lambda: {"ActiveState": "active", "ControlGroup": CGROUP,
                                                          "InvocationID": "replacement", "MainPID": "4100"})
    monkeypatch.setattr(probe.BaseSystem, "stop", lambda *_: pytest.fail("stop called"))
    with pytest.raises(RuntimeError, match="changed"):
        system.stop("owned-invocation", CGROUP)


def test_physical_gpu_reserve_is_fail_closed(monkeypatch):
    monkeypatch.setattr(probe.BaseSystem, "health", lambda *_: None)
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *_args, **_kwargs:
                        "0, 8192\n1, 8192\n2, 2047\n3, 8192\n4, 8192\n5, 8192\n6, 100\n")
    assert probe.System().health(CGROUP) == "gpu_physical_reserve_below_2gib"
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *_args, **_kwargs:
                        "0, 8192\n1, 8192\n2, 2048\n3, 8192\n4, 8192\n5, 8192\n")
    assert probe.System().health(CGROUP) is None
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *_args, **_kwargs: "0, 8192\n")
    assert probe.System().health(CGROUP) == "gpu_free_memory_unavailable"


def test_main_pid_requires_exact_command_environment_and_cgroup(tmp_path):
    pid = 4100
    proc = tmp_path / str(pid)
    proc.mkdir()
    (proc / "stat").write_text(f"{pid} (torchrun main) S " + "0 " * 18 + "123 " + "0 " * 30)
    (proc / "cgroup").write_text(f"0::{CGROUP}\n")
    (proc / "cmdline").write_bytes(b"/python\0" + b"\0".join(
        part.encode() for part in probe.COMMAND[4:]) + b"\0")
    (proc / "environ").write_bytes(b"\0".join(part.encode() for part in probe.COMMAND[1:4]) + b"\0")
    interpreter = Path(probe.TORCHRUN).open().readline().strip().removeprefix("#!")
    (proc / "exe").symlink_to(interpreter)
    system = probe.System(proc_root=tmp_path)
    assert system.main_identity(pid, CGROUP) == (pid, 123)
    (proc / "cmdline").write_bytes(b"/python\0other-script\0")
    with pytest.raises(RuntimeError, match="command"):
        system.main_identity(pid, CGROUP)
    (proc / "cgroup").write_text("0::/unrelated.service\n")
    with pytest.raises(RuntimeError, match="owned cgroup"):
        system.main_identity(pid, CGROUP)


def test_real_system_python_preflight():
    result = subprocess.run(["/usr/bin/python3", str(LAB / "orchestration/ckptback0_stall_monitor_v1.py"),
                             "--preflight"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"ready: {probe.UNIT}"
