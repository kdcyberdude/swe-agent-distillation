"""CPU checks for immutable CKPT1 linkage and exception timing."""

from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_ckpt_back_probe_v1 as probe


def args():
    return Namespace(base=probe.MODEL, output_dir=probe.OUTPUT,
                     forward_receipt=probe.FORWARD, phase="backward", max_seconds=900)


def test_exact_six_forward_receipts_and_manifest_are_pinned(monkeypatch):
    for rank in range(6):
        row = probe.validate_forward(rank, probe.MODEL_SHA256)
        assert row["rank"] == rank
        assert row["observed_is_gradient_checkpointing"] is True
    monkeypatch.setattr(probe, "FORWARD_SHA256", ("0" * 64,) + probe.FORWARD_SHA256[1:])
    with pytest.raises(ValueError, match="receipt bytes changed"):
        probe.validate_forward(2, probe.MODEL_SHA256)


def test_changed_source_cap_state_or_forward_path_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="frozen contract"):
        probe.validate_forward(2, "changed")
    fixture = args()
    fixture.phase = "forward"
    with pytest.raises(ValueError, match="exact"):
        probe.run(fixture)
    fixture = args()
    fixture.output_dir = tmp_path
    with pytest.raises(ValueError, match="exact"):
        probe.run(fixture)
    monkeypatch.setattr(probe.base, "CAP_GIB", {"5090": 23.0, "4090": 20.5})
    with pytest.raises(RuntimeError, match="caps changed"):
        probe.run(args())


def test_first_backward_exception_saved_before_teardown(tmp_path, monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(probe, "OUTPUT", tmp_path)
    monkeypatch.setenv("LOCAL_RANK", "2")
    destroyed = []

    def destroy():
        row = json.loads((tmp_path / "backward_exception_rank_2.json").read_text())
        assert row["exception_type"] == "builtins.RuntimeError"
        assert row["latest_phase"] == "before_backward"
        assert row["phase"] == "backward"
        assert row["forward_receipt_sha256"] == probe.FORWARD_SHA256[2]
        destroyed.append(True)

    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    monkeypatch.setattr(probe.base, "phase", lambda _rank, name: {"gpu_free_gib": 5.0,
                                                                 "phase": name, "rank": 2})

    def failed_run(_args):
        try:
            probe.base.phase(2, "before_backward")
            raise RuntimeError("backward failed")
        finally:
            dist.destroy_process_group()

    monkeypatch.setattr(probe.base, "run", failed_run)
    fixture = args()
    fixture.output_dir = tmp_path
    monkeypatch.setattr(probe, "OUTPUT", tmp_path)
    with pytest.raises(RuntimeError, match="backward failed"):
        probe.run(fixture)
    assert destroyed == [True]


def test_qv_gradient_hooks_emit_real_backward_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "OUTPUT", tmp_path)
    monkeypatch.setenv("LOCAL_RANK", "2")
    installed = []

    class Handle:
        def remove(self):
            pass

    class Param:
        requires_grad = True

        def register_hook(self, hook):
            installed.append(hook)
            return Handle()

    class Policy:
        def named_parameters(self):
            return [("layers.0.q_proj.lora_B.weight", Param()),
                    ("layers.0.v_proj.lora_B.weight", Param())]

    monkeypatch.setattr(probe.base, "init_qat_fsdp2_policy", lambda *_: (Policy(), None))
    monkeypatch.setattr(probe, "install_layer_trace", lambda *_: [])
    monkeypatch.setattr(probe, "install_operation_trace", lambda *_: lambda: None)

    def fixture_run(_args):
        probe.base.init_qat_fsdp2_policy(object(), probe.MODEL)
        assert len(installed) == 2
        for hook in installed:
            gradient = object()
            assert hook(gradient) is gradient
        raise RuntimeError("end fixture")

    monkeypatch.setattr(probe.base, "run", fixture_run)
    fixture = args()
    fixture.output_dir = tmp_path
    with pytest.raises(RuntimeError, match="end fixture"):
        probe.run(fixture)
    trace = [json.loads(row) for row in (tmp_path / "trace_rank_2.jsonl").read_text().splitlines()]
    markers = [row for row in trace if row.get("boundary") == "backward_progress"]
    assert len(markers) == 2
    assert {row["parameter"] for row in markers} == {
        "layers.0.q_proj.lora_B.weight", "layers.0.v_proj.lora_B.weight"}


def test_zero_local_shard_allowed_when_distributed_norm_is_nonzero():
    torch = pytest.importorskip("torch")

    class Param:
        requires_grad = True

        def __init__(self, values):
            self.grad = torch.tensor(values)

    class Policy:
        def named_parameters(self):
            return [("layers.0.q_proj.lora_B.weight", Param([0.0])),
                    ("layers.0.v_proj.lora_B.weight", Param([0.0]))]

    result = probe.local_gradient_audit(Policy(), lambda _: {
        "q_lora_B_grad_norm": 1.0, "v_lora_B_grad_norm": 1.0,
        "frozen_base_parameters_with_grad": 0, "nonfinite_adapter_gradients": 0})
    assert result["local_q_lora_B_grad_norm"] == 0.0
    assert result["local_v_lora_B_grad_norm"] == 0.0


def test_manifest_declares_replaced_heuristic_and_no_update():
    manifest = json.loads((probe.OUTPUT / "manifest.json").read_text())
    assert manifest["id"] == "Q0A1025CKPTBACK0"
    assert manifest["command"][8] == str(LAB / "adapters/qat_attention_1025_ckpt_back_probe_v1.py")
    assert manifest["resource_request"]["per_gpu_allocator_cap_gib_by_index"] == [21, 21, 19, 19, 19, 21]
    assert manifest["frozen_backward_contract"]["historical_peak_plus_4gib_gate"] == "replaced_for_diagnostic_only"
    assert manifest["frozen_backward_contract"]["optimizer_step"] is False
