"""CPU fixture for one shared inherited/update trace descriptor."""

from argparse import Namespace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "orchestration"))
import qat_attention_1025_ckpt_back_probe_v2 as backward
import qat_attention_1025_ckpt_update_probe_v2 as update
import ckptupdate1_stall_monitor_v1 as monitor


EVENTS = ("aggregate_gradient_audit_complete", "adamw_scheduler_step_complete",
          "export_complete", "post_update_score_complete", "reload_verified")


def args(root):
    return Namespace(base=backward.MODEL, output_dir=root, forward_receipt=backward.FORWARD,
                     phase="backward", max_seconds=900)


def test_new_root_still_pins_historical_backward_receipts(monkeypatch):
    update.validate_args(args(update.OUTPUT))
    backward.validate_args(args(backward.OUTPUT))
    monkeypatch.setattr(update, "BACKWARD_SHA256", ("0" * 64,) + update.BACKWARD_SHA256[1:])
    with pytest.raises(ValueError, match="receipt changed"):
        update.validate_args(args(update.OUTPUT))


def test_one_writer_survives_inherited_and_all_update_markers(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(backward, "OUTPUT", tmp_path)
    monkeypatch.setattr(backward.faulthandler, "register", lambda *_args, **_kw: None)
    monkeypatch.setattr(backward.faulthandler, "unregister", lambda *_args, **_kw: None)
    monkeypatch.setattr(backward.base, "phase", lambda rank, name: {
        "rank": rank, "phase": name, "gpu_free_gib": 5.0})
    monkeypatch.setattr(backward.base, "configure_gradient_checkpointing", lambda *_args, **_kw: True)
    monkeypatch.setattr(backward.base, "init_qat_fsdp2_policy", lambda policy, _model: (policy, None))
    monkeypatch.setattr(backward, "install_layer_trace", lambda _policy, emit: (
        emit({"event": "inherited_layer_marker", "boundary": "layer_prepend",
              "layer": 0, "monotonic_ns": backward.time.monotonic_ns()}) or []))
    monkeypatch.setattr(backward, "install_operation_trace", lambda *_args: lambda: None)
    monkeypatch.setattr(backward, "local_gradient_audit", lambda policy, original: {
        **original(policy), "local_q_lora_B_grad_norm": 0.0,
        "local_v_lora_B_grad_norm": 0.0})

    gradients = {"q_lora_B_grad_norm": 1.0, "v_lora_B_grad_norm": 2.0,
                 "frozen_base_parameters_with_grad": 0, "nonfinite_adapter_gradients": 0}

    class Handle:
        def remove(self):
            pass

    class Param:
        requires_grad = True

        def register_hook(self, _hook):
            return Handle()

    class Policy:
        text_model = SimpleNamespace(is_gradient_checkpointing=True)

        def named_parameters(self):
            return [("layers.0.q_proj.lora_B.weight", Param()),
                    ("layers.0.v_proj.lora_B.weight", Param())]

    def fake_base_run(_args):
        policy, _ = backward.base.init_qat_fsdp2_policy(Policy(), backward.MODEL)
        assert backward.base.configure_gradient_checkpointing(policy, disabled=False) is True
        backward.base.phase(2, "before_backward")
        backward.base.phase(2, "after_backward")
        audited = backward.base.gradient_audit(policy)
        return {"phase": "backward", "rank": 2, "optimizer_step": False,
                "gradient_checkpointing": True, "loss": 1.0,
                "allocator_guard": {"allocator_cap_gib": 19.0}, "gradients": audited}

    monkeypatch.setattr(backward.base, "run", fake_base_run)

    def fake_update(policy, original, emit):
        for event in EVENTS:
            emit({"event": event, "boundary": "backward_progress",
                  "monotonic_ns": backward.time.monotonic_ns()})
        return gradients

    result = backward.run(args(tmp_path), update_audit=fake_update)
    assert result["phase"] == "backward"
    rows = [json.loads(line) for line in (tmp_path / "trace_rank_2.jsonl").read_bytes().splitlines()]
    assert sum(row.get("event") == "inherited_layer_marker" for row in rows) == 1
    assert [row["event"] for row in rows if row.get("event") in EVENTS] == list(EVENTS)
    assert rows[-1]["event"] == "trace_complete"
    assert monitor.strict_trace(tmp_path / "trace_rank_2.jsonl", 2, terminal=True)["complete"]
    assert all(row["rank"] == 2 for row in rows)


def test_update_wrapper_passes_shared_emit_callback(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(update, "OUTPUT", tmp_path)
    monkeypatch.setattr(update, "validate_args", lambda _: None)
    emitted = []
    payload = {"optimizer_step_count": 1, "adapter_export_reload": True}

    def fake_update(policy, original, emit, rank):
        assert rank == 0
        assert original is sentinel
        for event in EVENTS:
            update.trace(emit, event)
        return {"q_lora_B_grad_norm": 1.0}, payload

    def sentinel(_):
        return None

    def fake_backward(_args, *, update_audit):
        audited = update_audit(object(), sentinel, emitted.append)
        return {"rank": 0, "phase": "backward", "status": "pass",
                "optimizer_step": False, "gradients": audited}

    monkeypatch.setattr(update, "update_after_audit", fake_update)
    monkeypatch.setattr(update.backward, "run", fake_backward)
    result = update.run(args(tmp_path))
    assert result["optimizer_step_count"] == 1
    assert [row["event"] for row in emitted] == list(EVENTS)
    assert all(row["boundary"] == "backward_progress" for row in emitted)


def test_update_writer_error_receipt_is_durable_before_teardown(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(update, "OUTPUT", tmp_path)
    monkeypatch.setattr(update, "validate_args", lambda _: None)

    def failed_update(_policy, _original, emit, _rank):
        update.trace(emit, "adamw_scheduler_step_complete")
        raise AssertionError("unreachable")

    def short_write(_row):
        raise OSError("Short trace write: 7/80 bytes")

    def fake_backward(_args, *, update_audit):
        try:
            update_audit(object(), lambda _: None, short_write)
        finally:
            row = json.loads((tmp_path / "update_exception_rank_0.json").read_text())
            assert row["exception_type"] == "OSError"
            assert row["phase"] == "optimizer_export_resume"

    monkeypatch.setattr(update, "update_after_audit", failed_update)
    monkeypatch.setattr(update.backward, "run", fake_backward)
    with pytest.raises(OSError, match="Short trace write"):
        update.run(args(tmp_path))
    assert not (tmp_path / "rank_0.json").exists()


def test_complete_malformed_line_and_saved_update0_pattern_fail(tmp_path):
    path = tmp_path / "trace_rank_0.jsonl"
    path.write_bytes(b'{"rank":0,"event":"stack_signal_ready","monotonic_ns":1}\n'
                     b', "monotonic_ns": 2}\n')
    with pytest.raises(monitor.TraceIntegrityError, match="Malformed complete"):
        monitor.strict_trace(path, 0)
    frozen = LAB / "experiments/Q0A1025CKPTUPDATE0/trace_rank_0.jsonl"
    with pytest.raises(monitor.TraceIntegrityError, match="Malformed complete"):
        monitor.strict_trace(frozen, 0, terminal=True)


def test_only_active_unterminated_tail_is_temporarily_allowed(tmp_path):
    path = tmp_path / "trace_rank_0.jsonl"
    path.write_bytes(b'{"rank":0,"event":"stack_signal_ready","monotonic_ns":1}\n'
                     b'{"rank":0,"event":"partial"')
    assert monitor.strict_trace(path, 0)["partial_tail"] is True
    with pytest.raises(monitor.TraceIntegrityError, match="Unterminated"):
        monitor.strict_trace(path, 0, terminal=True)


class FakeSystem:
    def __init__(self):
        self.main_binding = None
        self.active = True
        self.stops = []

    def properties(self):
        unit = monitor.UNIT
        cgroup = (f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/"
                  f"app.slice/{unit}")
        return {"ActiveState": "active" if self.active else "inactive",
                "ControlGroup": cgroup, "InvocationID": "fixed-invocation", "MainPID": "4100"}

    def main_identity(self, pid, cgroup):
        assert pid == 4100
        return (pid, 123)

    def health(self, cgroup):
        return None

    def stop(self, invocation, cgroup):
        assert invocation == "fixed-invocation"
        self.stops.append(cgroup)


def test_monitor_stops_owned_unit_on_complete_malformed_line(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(monitor, "assert_launch", lambda _: "exact-command")
    for rank in range(6):
        path = tmp_path / f"trace_rank_{rank}.jsonl"
        path.write_text(json.dumps({"rank": rank, "event": "layer_enter",
                                    "layer": 0, "boundary": "layer_prepend",
                                    "monotonic_ns": 1_000_000_000}) + "\n")
    with (tmp_path / "trace_rank_2.jsonl").open("a") as stream:
        stream.write(', "monotonic_ns": 1500000000}\n')
    system = FakeSystem()
    watched = monitor.Monitor(system, lambda: 2_000_000_000)
    assert not watched.tick()
    assert len(system.stops) == 1
    assert watched.receipt("stop.json")["reason"] == "rank_2_trace_integrity"


def test_terminal_monitor_records_missing_markers_as_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(monitor, "assert_launch", lambda _: "exact-command")
    for rank in range(6):
        (tmp_path / f"trace_rank_{rank}.jsonl").write_text(json.dumps({
            "rank": rank, "event": "layer_enter", "layer": 0,
            "boundary": "layer_prepend", "monotonic_ns": 1_000_000_000}) + "\n")
    system = FakeSystem()
    watched = monitor.Monitor(system, lambda: 2_000_000_000)
    assert watched.tick()
    system.active = False
    with pytest.raises(monitor.TraceIntegrityError, match="trace_complete"):
        watched.tick()
    assert watched.receipt("terminal_trace.json")["status"] == "failed"
