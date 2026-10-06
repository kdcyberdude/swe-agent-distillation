import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orchestration"))
from stack_monitor import Monitor, System, UNIT


CGROUP = (f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/"
          f"app.slice/{UNIT}")


class FakeSystem:
    def __init__(self):
        self.live = {100 + rank: 10 + rank for rank in range(6)}
        self.signals = []
        self.stops = 0
        self.reason = None

    def properties(self):
        return {"ActiveState": "active", "ControlGroup": CGROUP, "InvocationID": "fresh"}

    def identity(self, pid, cgroup):
        assert cgroup == CGROUP
        return self.live.get(pid)

    def health(self, cgroup):
        return self.reason

    def signal(self, pid, start_ticks, cgroup):
        assert self.identity(pid, cgroup) == start_ticks
        self.signals.append(pid)

    def stop(self, invocation, cgroup):
        assert invocation == self.properties()["InvocationID"]
        assert cgroup == self.properties()["ControlGroup"]
        self.stops += 1


def traces(root, boundary_ns=1_000_000_000):
    for rank in range(6):
        rows = [
            {"rank": rank, "event": "stack_signal_ready", "signal": "SIGUSR1",
             "pid": 100 + rank, "monotonic_ns": 500_000_000},
            {"rank": rank, "boundary": "layer_prepend", "event": "enter",
             "layer": 0, "monotonic_ns": boundary_ns},
        ]
        (root / f"trace_rank_{rank}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        (root / f"stack_rank_{rank}.txt").touch()


def test_rank_local_signal_once_restart_and_dump(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sysconf", lambda _: 100)
    system = FakeSystem()
    traces(tmp_path)
    monitor = Monitor(tmp_path, system, lambda: 32_000_000_000)
    assert monitor.tick()
    assert system.signals == list(range(100, 106))
    assert monitor.tick()
    assert Monitor(tmp_path, system, lambda: 40_000_000_000).tick()
    assert len(system.signals) == 6
    (tmp_path / "stack_rank_0.txt").write_text("Current thread\n")
    assert monitor.tick()
    assert monitor.receipt("dump_rank_0.json")["bytes"] > 0
    assert monitor.receipt("dump_rank_1.json") is None


def test_rank_local_progress_and_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sysconf", lambda _: 100)
    system = FakeSystem()
    traces(tmp_path)
    with (tmp_path / "trace_rank_0.jsonl").open("a") as output:
        output.write(json.dumps({"rank": 0, "boundary": "sdpa_call", "event": "enter",
                                 "layer": 8, "monotonic_ns": 100_000_000_000}) + "\n")
    monitor = Monitor(tmp_path, system, lambda: 122_000_000_000)
    assert not monitor.tick()
    assert system.stops == 1
    assert "rank_1" in monitor.receipt("stop.json")["reason"]
    assert system.signals == []
    assert not monitor.tick()
    assert system.stops == 1


def test_recycled_rank_and_pressure_stop_only_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sysconf", lambda _: 100)
    system = FakeSystem()
    traces(tmp_path)
    system.live[100] = 6000  # start after ready row
    monitor = Monitor(tmp_path, system, lambda: 32_000_000_000)
    assert not monitor.tick()
    assert system.signals == []
    assert system.stops == 1
    other = tmp_path / "other"
    other.mkdir()
    traces(other)
    system2 = FakeSystem()
    system2.reason = "cgroup_swap"
    pressure = Monitor(other, system2, lambda: 2_000_000_000)
    assert not pressure.tick()
    assert pressure.receipt("stop.json")["reason"] == "cgroup_swap"


def test_proc_identity_requires_exact_cgroup_and_start_ticks(tmp_path):
    proc = tmp_path / "proc"
    rank = proc / "123"
    rank.mkdir(parents=True)
    (rank / "stat").write_text("123 (rank worker) S " + "0 " * 18 + "1234 " + "0 " * 30)
    (rank / "cgroup").write_text("0::" + CGROUP + "\n")
    system = System(proc_root=proc)
    assert system.identity(123, CGROUP) == 1234
    assert system.identity(123, "/system.slice/unrelated.service") is None


def test_user_systemd_scope_and_unrelated_cgroup_rejected(tmp_path, monkeypatch):
    import stack_monitor

    calls = []

    def show(args, text):
        calls.append(args)
        return ("ActiveState=active\nControlGroup=" + CGROUP +
                "\nInvocationID=fresh\n")

    def stop(args, check):
        calls.append(args)

    monkeypatch.setattr(stack_monitor.subprocess, "check_output", show)
    monkeypatch.setattr(stack_monitor.subprocess, "run", stop)
    system = System()
    assert system.properties()["ControlGroup"] == CGROUP
    system.stop("fresh", CGROUP)
    assert calls[0][:3] == ["systemctl", "--user", "show"]
    assert calls[2] == ["systemctl", "--user", "stop", UNIT]

    class WrongGroup(FakeSystem):
        def properties(self):
            props = super().properties()
            props["ControlGroup"] = CGROUP.replace(UNIT, "unrelated.service")
            return props

    monitor = Monitor(tmp_path, WrongGroup())
    import pytest
    with pytest.raises(RuntimeError, match="trustworthy cgroup"):
        monitor.tick()


def test_replacement_invocation_is_not_stopped(monkeypatch):
    import pytest
    import stack_monitor

    commands = []

    def show(args, text):
        commands.append(args)
        return ("ActiveState=active\nControlGroup=" + CGROUP +
                "\nInvocationID=replacement\n")

    monkeypatch.setattr(stack_monitor.subprocess, "check_output", show)
    monkeypatch.setattr(stack_monitor.subprocess, "run", lambda *args, **kwargs: commands.append(args))
    with pytest.raises(RuntimeError, match="replacement"):
        System().stop("original", CGROUP)
    assert len(commands) == 1


def test_preflight_and_pinned_unit(monkeypatch):
    import pytest
    import stack_monitor

    assert UNIT == "grpo-lab-q0a1025math_stack.service"
    calls = []
    monkeypatch.setattr(stack_monitor.os, "pidfd_open", lambda pid: 99, raising=False)
    monkeypatch.setattr(stack_monitor.os, "close", lambda fd: calls.append(("close", fd)))
    monkeypatch.setattr(stack_monitor.signal, "pidfd_send_signal", lambda *args: None, raising=False)
    monkeypatch.setattr(stack_monitor.subprocess, "run", lambda args, **kwargs: calls.append(tuple(args)))
    stack_monitor.preflight()
    assert ("close", 99) in calls
    assert ("systemctl", "--user", "show-environment") in calls
    monkeypatch.delattr(stack_monitor.os, "pidfd_open")
    with pytest.raises(RuntimeError, match="/usr/bin/python3"):
        stack_monitor.preflight()

    assert stack_monitor.ARTIFACT_ROOT == (
        Path(__file__).resolve().parents[1] / "experiments/Q0A1025MATH_STACK")
    monkeypatch.setattr(sys, "argv", ["stack_monitor.py", "--unit", "gemma-swe-task-atlas.service"])
    with pytest.raises(SystemExit):
        stack_monitor.main()
    monkeypatch.setattr(sys, "argv", ["stack_monitor.py", "--output-dir", "/tmp/other"])
    with pytest.raises(SystemExit):
        stack_monitor.main()


def test_replaced_unit_between_tick_and_stop_is_not_stopped(tmp_path, monkeypatch):
    import pytest
    import stack_monitor

    calls = []

    class Replaced(System):
        def properties(self):
            calls.append("show")
            return {"ActiveState": "active", "ControlGroup": CGROUP,
                    "InvocationID": "fresh" if len(calls) == 1 else "replacement"}

        def health(self, cgroup):
            return "cgroup_swap"

    monkeypatch.setattr(stack_monitor.subprocess, "run", lambda *args, **kwargs: calls.append("stop"))
    monitor = Monitor(tmp_path, Replaced(), lambda: 1_000_000_000)
    with pytest.raises(RuntimeError, match="replacement"):
        monitor.tick()
    assert calls == ["show", "show"]
    assert monitor.receipt("stop.json")["status"] == "intent"
