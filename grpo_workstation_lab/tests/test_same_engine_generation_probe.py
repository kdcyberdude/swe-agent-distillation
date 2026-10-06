"""CPU-only, no-launch checks of SAMEENG0 provenance and numerical gates."""

import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import same_engine_generation_probe as probe


def test_manifest_source_pins_and_frozen_prompt():
    manifest = probe.validate_manifest()
    assert manifest["max_new_tokens"] == 4
    assert manifest["sampling"] == {"temperature": 1, "top_p": 1,
                                    "top_k": 0, "min_p": 0,
                                    "penalties": 0, "watermarking": False}
    from replay_v3_first import validate_capture
    assert len(validate_capture()["prompt"]) == 1302
    probe.validate_frozen_source_files()
    assert probe.stop_ids() == {1, 50, 106}


def test_changed_source_pin_rejected(tmp_path, monkeypatch):
    row = json.loads(probe.MANIFEST.read_text())
    row["code_sha256"]["benchmarks/resum_training.py"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(row))
    monkeypatch.setattr(probe, "MANIFEST", path)
    with pytest.raises(ValueError, match="same-engine source changed"):
        probe.validate_manifest()


def test_same_engine_comparison_requires_every_finite_score():
    good = probe.compare_same_engine([-2.0, -3.0], [-2.01, -3.01])
    assert good["within_frozen_diagnostic_limits"]
    assert good["per_token_signed_delta_nats"] == pytest.approx([-.01, -.01])
    bad = probe.compare_same_engine([-2.0, -3.0], [-2.0, -3.11])
    assert bad["mean_absolute_nats"] < .02 or bad["max_absolute_nats"] > .10
    assert not bad["within_frozen_diagnostic_limits"]
    with pytest.raises(ValueError, match="absent or nonfinite"):
        probe.compare_same_engine([-2.0], [float("nan")])
    with pytest.raises(ValueError, match="absent or nonfinite"):
        probe.compare_same_engine([], [])


def test_rank0_behavior_can_fail_despite_rank_local_self_consistency():
    rank0_emitted = [-1.0, -2.0]
    rank4_emitted = [-1.2, -2.2]
    rank4_teacher = [-1.2, -2.2]
    assert probe.compare_same_engine(rank4_emitted, rank4_teacher)[
        "within_frozen_diagnostic_limits"]
    assert not probe.compare_same_engine(rank0_emitted, rank4_teacher)[
        "within_frozen_diagnostic_limits"]


def test_six_rank_summary_fails_on_one_rank_or_divergent_ids():
    rows = [{"rank": rank, "score_pass": True, "identical_generated_ids": True,
             "generated_token_ids": [42], "rank_report_sha256": str(rank)}
            for rank in range(6)]
    assert probe.summary(rows)["status"] == "passed_bounded_diagnostic"
    rows[3]["score_pass"] = False
    failed = probe.summary(rows)
    assert failed["status"] == "failed_same_engine_gate"
    assert failed["rank_results"] == rows
    rows[3]["score_pass"] = True
    rows[5]["identical_generated_ids"] = False
    assert probe.summary(rows)["status"] == "failed_same_engine_gate"
    with pytest.raises(ValueError, match="six rank receipts"):
        probe.summary(rows[:5])


def test_coordinated_progress_gate_aborts_on_one_rank_swap(monkeypatch):
    monkeypatch.setattr(probe, "host_headroom_gib", lambda: 200.0)
    monkeypatch.setattr(probe, "swap_counter_bytes", lambda: 0)
    class FakeDist:
        def all_gather_object(self, rows, local):
            for rank in range(6):
                rows[rank] = dict(local, swap_bytes=1 if rank == 4 else 0)
    monkeypatch.setattr(probe.time, "monotonic", lambda: 100)
    with pytest.raises(ValueError, match="coordinated wall/RAM/zero-swap"):
        probe.progress_gate(FakeDist(), 0, 0)


def test_swap_counter_resolves_current_process_cgroup(tmp_path, monkeypatch):
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice/example.scope\n")
    root = tmp_path / "sys_fs_cgroup"
    counter = root / "user.slice/example.scope/memory.swap.current"
    counter.parent.mkdir(parents=True)
    counter.write_text("0\n")
    monkeypatch.setattr(probe, "CGROUP_FILE", proc)
    monkeypatch.setattr(probe, "CGROUP_ROOT", root)
    assert probe.swap_counter_path() == counter.resolve()
    probe.cgroup_zero_swap()
    counter.write_text("4096\n")
    with pytest.raises(ValueError, match="swap must remain zero"):
        probe.cgroup_zero_swap()


def test_generation_config_eos_and_sampling_drift_rejected(tmp_path, monkeypatch):
    row = json.loads(probe.MANIFEST.read_text())
    row["sampling"]["top_p"] = .95
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(row))
    monkeypatch.setattr(probe, "MANIFEST", path)
    with pytest.raises(ValueError, match="neutral sampling differs"):
        probe.validate_manifest()
