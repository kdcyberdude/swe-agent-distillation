"""CPU-only checks of event delivery, lifecycle gating and durable cursors."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("gpu_queue_notify", Path(__file__).with_name("gpu_queue_notify.py"))
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


class RPC:
    def __init__(self, runtime="active", goal="active", cwd=watch.ROOT):
        self.runtime, self.goal, self.cwd, self.calls = runtime, goal, cwd, []

    def request(self, method, params):
        self.calls.append((method, params))
        if method == "thread/read":
            return {"thread": {"cwd": str(self.cwd), "status": {"type": self.runtime}}}
        if method == "thread/goal/get":
            return {"goal": {"status": self.goal}}
        if method == "thread/turns/list":
            return {"data": [{"id": "current-turn", "status": "inProgress"}]}
        return {"turnId": "current-turn"}


def install(monkeypatch, rpc):
    @contextmanager
    def fake(_):
        yield rpc
    monkeypatch.setattr(watch, "client", fake)


def fixture(queue):
    (queue / "events.jsonl").write_text(json.dumps({"utc": "now", "event": "state_changed", "availability": {"0": ["free", False]}}) + "\n")
    (queue / "status.json").write_text(json.dumps({"utc": watch.datetime.now(watch.timezone.utc).isoformat(), "availability": {"0": ["free", False]}, "pending": []}))


def test_active_delivery_preserves_settings_and_does_not_repeat(tmp_path, monkeypatch):
    fixture(tmp_path)
    rpc = RPC()
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 120)
    calls = [p for m, p in rpc.calls if m == "turn/steer"]
    assert len(calls) == 1 and calls[0]["expectedTurnId"] == "current-turn"
    assert set(calls[0]) == {"threadId", "input", "clientUserMessageId", "expectedTurnId"}
    assert "Automated GPU availability event" in calls[0]["input"][0]["text"]
    watch.tick(tmp_path, "target", Path("unused"), 120)
    assert sum(m.startswith("turn/") for m, _ in rpc.calls) == 1


def test_idle_active_goal_wakes_only_existing_thread(tmp_path, monkeypatch):
    fixture(tmp_path)
    rpc = RPC(runtime="idle")
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 0)
    calls = [(m, p) for m, p in rpc.calls if m.startswith("turn/")]
    assert len(calls) == 1 and calls[0][0] == "turn/start"
    assert calls[0][1]["threadId"] == "target"
    assert not any(m in ("thread/start", "thread/resume") for m, _ in rpc.calls)


@pytest.mark.parametrize("goal", ["paused", "complete", "blocked", "budgetLimited", "usageLimited"])
def test_inactive_goal_pauses_dispatch_without_waking(tmp_path, monkeypatch, goal):
    fixture(tmp_path)
    rpc = RPC(goal=goal)
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 0)
    assert (tmp_path / "GOAL_INACTIVE").read_text().strip() == goal
    assert not any(m.startswith("turn/") for m, _ in rpc.calls)


def test_resume_does_not_clear_manual_pause(tmp_path):
    (tmp_path / "PAUSED").touch()
    (tmp_path / "GOAL_INACTIVE").touch()
    watch.goal_state(RPC(), "target", tmp_path)
    assert not (tmp_path / "GOAL_INACTIVE").exists()
    assert (tmp_path / "PAUSED").exists()


def test_wrong_project_cannot_receive_event(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        watch.goal_state(RPC(cwd=tmp_path), "target", tmp_path)


def test_cooldown_retains_pending_events_and_incomplete_line(tmp_path, monkeypatch):
    fixture(tmp_path)
    rpc = RPC()
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 120)
    before = json.loads((tmp_path / "notify-cursor.json").read_text())["offset"]
    with (tmp_path / "events.jsonl").open("a") as file:
        file.write(json.dumps({"event": "job_finished", "label": "next"}) + "\n")
        complete = file.tell()
        file.write('{"event":"state_changed"')
    watch.tick(tmp_path, "target", Path("unused"), 120)
    assert json.loads((tmp_path / "notify-cursor.json").read_text())["offset"] == before
    assert len(watch.pending(tmp_path, before)[0]) == 1
    watch.tick(tmp_path, "target", Path("unused"), 0)
    assert json.loads((tmp_path / "notify-cursor.json").read_text())["offset"] == complete


def test_check_sends_no_input_and_preserves_cursor(tmp_path, monkeypatch):
    fixture(tmp_path)
    rpc = RPC()
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 0, check=True)
    assert not any(m.startswith("turn/") for m, _ in rpc.calls)
    assert not (tmp_path / "notify-cursor.json").exists()


def test_debouncing_and_busy_transitions_do_not_interrupt_agent():
    assert not watch.important([{"event": "state_changed", "availability": {"0": ["debouncing", False]}}])
    assert not watch.important([{"event": "state_changed", "availability": {"0": ["compute_owned", False]}}])
    assert watch.important([{"event": "state_changed", "availability": {"0": ["lease_reserved", True]}}])


def test_stale_monitor_keeps_event_pending_without_sending(tmp_path, monkeypatch):
    fixture(tmp_path)
    (tmp_path / "status.json").write_text('{"utc":"2020-01-01T00:00:00+00:00"}')
    rpc = RPC()
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 0)
    assert not any(m.startswith("turn/") for m, _ in rpc.calls)
    assert not (tmp_path / "notify-cursor.json").exists()


def test_desktop_activity_flap_does_not_repeat_idle_notification(tmp_path, monkeypatch):
    fixture(tmp_path)
    rpc = RPC()
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 0)
    with (tmp_path / "events.jsonl").open("a") as file:
        file.write(json.dumps({"event": "state_changed", "availability": {"0": ["activity", False]}}) + "\n")
        file.write(json.dumps({"event": "state_changed", "availability": {"0": ["free", False]}}) + "\n")
    watch.tick(tmp_path, "target", Path("unused"), 0)
    assert sum(m.startswith("turn/") for m, _ in rpc.calls) == 1


def test_external_reservation_release_reports_same_gpu_available_again(tmp_path, monkeypatch):
    fixture(tmp_path)
    rpc = RPC()
    install(monkeypatch, rpc)
    watch.tick(tmp_path, "target", Path("unused"), 0)
    with (tmp_path / "events.jsonl").open("a") as file:
        file.write(json.dumps({"event": "state_changed", "availability": {"0": ["lease_reserved", False]}}) + "\n")
    watch.tick(tmp_path, "target", Path("unused"), 0)
    with (tmp_path / "events.jsonl").open("a") as file:
        file.write(json.dumps({"event": "state_changed", "availability": {"0": ["free", False]}}) + "\n")
    watch.tick(tmp_path, "target", Path("unused"), 0)
    assert sum(m.startswith("turn/") for m, _ in rpc.calls) == 2
