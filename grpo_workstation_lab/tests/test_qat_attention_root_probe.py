"""CPU checks of the one-factor Q0A8ROOT probe contract."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_root_probe as root_probe
from qat_attention_root_probe import (BASE, FREE_BEFORE_PHASE_GIB, LENGTHS,
                                      check_collective_headroom, inject_explicit_mask, selected_positions,
                                      validate_args)


def test_mask_hook_preserves_root_invocation_semantics():
    torch = pytest.importorskip("torch")

    class Text(torch.nn.Module):
        def forward(self, input_ids, use_cache=False, attention_mask=None):
            assert use_cache is False
            assert attention_mask is mask
            return input_ids.float().unsqueeze(-1)

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_model = Text()

        def forward(self, input_ids):
            return self.text_model(input_ids=input_ids, use_cache=False)

    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    mask = torch.ones_like(ids)
    policy = Policy()
    seen = []
    handle = policy.text_model.register_forward_pre_hook(
        inject_explicit_mask(ids, mask, seen), with_kwargs=True)
    try:
        hidden = policy(ids)
    finally:
        handle.remove()
    assert hidden.shape == (1, 8, 1)
    assert seen == [True]


def test_mask_hook_rejects_changed_ids_and_duplicate_call():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[2, 3]])
    hook = inject_explicit_mask(ids, torch.ones_like(ids), [])
    with pytest.raises(RuntimeError, match="Unexpected"):
        hook(None, (), {"input_ids": torch.tensor([[2, 4]]), "use_cache": False})
    seen = []
    hook = inject_explicit_mask(ids, torch.ones_like(ids), seen)
    hook(None, (), {"input_ids": ids, "use_cache": False})
    with pytest.raises(RuntimeError, match="more than once"):
        hook(None, (), {"input_ids": ids, "use_cache": False})


def test_probe_and_manifest_are_bounded():
    manifest = json.loads((LAB / "experiments/Q0A8ROOT/manifest.json").read_text())
    assert LENGTHS == {"small": 8}
    assert selected_positions(8) == (6, 7)
    assert FREE_BEFORE_PHASE_GIB == 7
    assert manifest["status"] == "cpu_prepared_not_authorized_for_gpu"
    assert manifest["sequence_tokens"] == 8
    assert manifest["attention_backend"] == "sdpa_math_only"
    assert manifest["optimizer_step"] is False
    assert manifest["resource_request"]["excluded_gpu_index"] == 6
    assert manifest["command"][-4:] == ["--mode", "small", "--max-seconds", "1800"]
    req = manifest["resource_request"]
    for key in ("disk_free_min_gib", "disk_output_quota_gib", "per_gpu_reserve_gib",
                "per_gpu_peak_vram_gib_estimate_by_index", "host_ram_peak_gib_estimate",
                "host_ram_reserve_gib", "cpu_threads", "timeout_seconds", "artifact_root"):
        assert key in req
    assert len(req["per_gpu_peak_vram_gib_estimate_by_index"]) == 6
    assert max(req["per_gpu_peak_vram_gib_estimate_by_index"][2:5]) + req["per_gpu_reserve_gib"] < 23
    script = LAB / "adapters/qat_attention_root_probe.py"
    assert hashlib.sha256(script.read_bytes()).hexdigest() == manifest["code_sha256"]["grpo_workstation_lab/adapters/qat_attention_root_probe.py"]


def test_other_modes_rejected():
    args = argparse.Namespace(base=BASE, mode="boundary", max_seconds=1800)
    with pytest.raises(ValueError, match="eight-token"):
        validate_args(args)


def test_collective_headroom_fails_for_one_low_rank():
    rows = [{"rank": rank, "gpu_free_gib": 8.0, "host_free_gib": 100.0}
            for rank in range(6)]
    check_collective_headroom(rows, minimum_gpu_gib=7.0, minimum_host_gib=40.0)
    rows[4]["gpu_free_gib"] = 1.5
    with pytest.raises(RuntimeError, match="Collective memory gate failed"):
        check_collective_headroom(rows, minimum_gpu_gib=7.0, minimum_host_gib=40.0)
    with pytest.raises(RuntimeError, match="Incomplete six-rank"):
        check_collective_headroom(rows[:5], minimum_gpu_gib=7.0, minimum_host_gib=40.0)


def test_collective_memory_gate_aborts_on_peer_low_memory(monkeypatch):
    monkeypatch.setattr(root_probe, "phase", lambda rank, name: {"rank": rank, "gpu_free_gib": 8.0})
    monkeypatch.setattr(root_probe, "host_headroom_gib", lambda: 100.0)

    class Collective:
        calls = 0

        def all_gather_object(self, output, local):
            self.calls += 1
            for rank in range(6):
                output[rank] = {**local, "rank": rank,
                                "gpu_free_gib": 1.0 if rank == 4 else 8.0}

    group = Collective()
    with pytest.raises(RuntimeError, match="Collective memory gate failed"):
        root_probe.collective_memory_gate(group, 0, "before_backward",
                                          minimum_gpu_gib=2.0, minimum_host_gib=40.0)
    assert group.calls == 1
