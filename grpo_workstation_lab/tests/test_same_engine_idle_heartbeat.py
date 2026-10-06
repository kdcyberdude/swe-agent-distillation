"""CPU fake-dist checks for the cached bridge idle collective protocol."""

from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import same_engine_server as bridge


def test_idle_over_600_seconds_has_matched_heartbeat_and_generate_order(monkeypatch):
    clock = [0.0]
    sent = []

    class RootDist:
        def broadcast_object_list(self, command, src):
            assert src == 0
            sent.append((clock[0], command[0].copy()))

    class Server:
        attempted = False
        timeout = None
        def handle_request(self):
            clock[0] += self.timeout
            if clock[0] == 701:
                sent.append((clock[0], {"op": "generate", "prompt": [1, 2]}))
                self.attempted = True

    server = Server()
    bridge.serve_with_idle_heartbeats(server, RootDist(), 0.0,
                                      clock=lambda: clock[0])
    assert server.timeout == 1
    assert clock[0] == 701
    assert len(sent) == 701
    assert all(row[1] == {"op": "heartbeat"} for row in sent[:700])
    assert sent[700][1] == {"op": "generate", "prompt": [1, 2]}
    assert max(b[0] - a[0] for a, b in zip(sent[:699], sent[1:700])) <= 1

    commands = [item[1] for item in sent] + [{"op": "stop"}]
    class WorkerDist:
        def broadcast_object_list(self, target, src):
            assert src == 0
            target[0] = commands.pop(0)
    calls = []
    monkeypatch.setattr(bridge, "_generate_all",
                        lambda *args: calls.append(args[4]))
    bridge.worker_command_loop(WorkerDist(), None, None, 1, [1, 2], {50}, 0.0)
    assert calls == [[1, 2]]
    assert commands == []


def test_worker_rejects_malformed_heartbeat_and_prompt():
    class WorkerDist:
        def __init__(self, command):
            self.command = command
        def broadcast_object_list(self, target, src):
            target[0] = self.command
    with pytest.raises(ValueError, match="heartbeat command differs"):
        bridge.worker_command_loop(WorkerDist({"op": "heartbeat", "prompt": [1]}),
                                   None, None, 1, [1], set(), 0.0)
    with pytest.raises(ValueError, match="rank command or prompt differs"):
        bridge.worker_command_loop(WorkerDist({"op": "generate", "prompt": [2]}),
                                   None, None, 1, [1], set(), 0.0)


def test_v1_manifest_pins_heartbeat_server_source():
    import same_engine_cached_server_v1 as v1
    row = v1.validate_code_pins()
    assert row["id"] == "SAMEENGCACHESERVE1"
    assert row["idle_heartbeat_seconds"] == 1
    assert row["code_sha256"]["grpo_workstation_lab/adapters/same_engine_server.py"] == \
           bridge.file_sha(bridge.ROOT / "grpo_workstation_lab/adapters/same_engine_server.py")
