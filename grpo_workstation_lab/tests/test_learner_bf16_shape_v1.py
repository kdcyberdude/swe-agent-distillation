"""CPU contract tests for the no-update BF16 reduction diagnostic."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import learner_bf16_shape_v1 as probe


def scores(offset=0.0):
    return [-0.01 * i + offset for i in range(probe.v2.SHARED_COUNT)]


def test_frozen_task_ids_and_saved_v2_baseline():
    case = probe.replay.validate_capture()
    variants = probe.v2.plan(case)
    assert (len(variants["A"]), len(variants["B"])) == (1394, 1485)
    assert {k: probe.v2.ids_sha(variants[k]) for k in ("A", "B")} == {
        "A": "0e13e79d7e36d06f99214535fadcd6750ac36e6c5cbb3bca48951ee0c97a2bb2",
        "B": "48392ec810379e49c2ee67d5d73cd1ab49c4b2b41635f45273393092fb3ab2e4"}
    assert probe.v2.sha(probe.BASELINE / "result.json") == probe.BASELINE_RESULT_SHA
    for rank in range(6):
        baseline = probe.baseline_scores(rank)
        assert set(baseline) == {"A", "B"}
        assert all(probe.finite92(v) for v in baseline.values())
        archived_masks = json.loads((probe.BASELINE / f"rank_{rank}.json").read_text())[
            "mask_rows"]
        assert all(set(archived_masks[label]) == {"sliding_attention", "full_attention"}
                   for label in ("A", "B"))


class FakeMatmul:
    allow_bf16_reduced_precision_reduction = True


def test_flag_restored_after_normal_and_exception():
    backend = FakeMatmul()
    with probe.reduction_mode(backend, False):
        assert backend.allow_bf16_reduced_precision_reduction is False
    assert backend.allow_bf16_reduced_precision_reduction is True
    with pytest.raises(RuntimeError, match="forward failure"):
        with probe.reduction_mode(backend, False):
            raise RuntimeError("forward failure")
    assert backend.allow_bf16_reduced_precision_reduction is True


def test_durable_score_precedes_marker_and_rejects_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "OUT", tmp_path)
    monkeypatch.setenv("INVOCATION_ID", "cpu-test")
    probe.phase_receipts(0, "false_B_repeat", scores(), "a" * 64,
                         probe.replay.UUIDS[0], "b" * 64, False)
    score_path = tmp_path / "phase_scores_rank_0_false_B_repeat.json"
    marker_path = tmp_path / "phase_rank_0_after_false_B_repeat.json"
    score = json.loads(score_path.read_text())
    marker = json.loads(marker_path.read_text())
    assert score["scores"] == scores()
    assert score["score_array_sha256"] == marker["score_array_sha256"]
    assert score["variant_id_sha256"] == marker["variant_id_sha256"]
    assert score["monotonic_ns"] <= marker["monotonic_ns"]
    with pytest.raises(ValueError, match="precedes score"):
        probe.phase_receipts(0, "false_B_repeat", scores(), "a" * 64,
                             probe.replay.UUIDS[0], "b" * 64, False)


def test_bad_score_cannot_publish_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "OUT", tmp_path)
    monkeypatch.setenv("INVOCATION_ID", "cpu-test")
    with pytest.raises(ValueError, match="invalid BF16"):
        probe.phase_receipts(0, "true_A", scores()[:-1], "a" * 64,
                             probe.replay.UUIDS[0], "b" * 64, True)
    assert list(tmp_path.iterdir()) == []


def test_marker_write_failure_preserves_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "OUT", tmp_path)
    monkeypatch.setenv("INVOCATION_ID", "cpu-test")
    original = probe.v2.atomic_new_json
    def fail_marker(path, row):
        if path.name.startswith("phase_rank_"):
            raise OSError(28, "No space left on device")
        return original(path, row)
    monkeypatch.setattr(probe.v2, "atomic_new_json", fail_marker)
    with pytest.raises(OSError, match="No space left"):
        probe.phase_receipts(0, "true_B", scores(), "a" * 64,
                             probe.replay.UUIDS[0], "b" * 64, True)
    assert (tmp_path / "phase_scores_rank_0_true_B.json").exists()
    assert not (tmp_path / "phase_rank_0_after_true_B.json").exists()


def test_decision_requires_baseline_and_false_repeat_stability():
    baseline = {"A": scores(), "B": scores()}
    sample = {"true_A": scores(), "true_B": scores(),
              "false_A": scores(), "false_B": scores(),
              "false_B_repeat": scores()}
    assert probe.compare(sample, baseline)["interpretation"] == "reduction_flag_not_decisive"
    sample["true_A"] = scores(1e-3)
    assert probe.compare(sample, baseline)["interpretation"] == "baseline_not_reproduced"
    sample["true_A"] = scores()
    sample["false_B_repeat"] = scores(1e-3)
    assert probe.compare(sample, baseline)["interpretation"] == "false_repeat_unstable"
    sample["false_B_repeat"] = scores()
    sample["false_A"] = scores(1e-3)
    result = probe.compare(sample, baseline)
    assert result["interpretation"] == "reduction_flag_changes_shape_difference"
    assert result["v3_parity_gate"] == "still_failed_unchanged"
    sample["true_A"] = scores(1e-3)
    baseline["A"] = scores(1e-3)
    sample["false_A"] = scores(-1e-3)
    assert probe.compare(sample, baseline)["interpretation"] == \
        "reduction_flag_changes_shape_difference"


def test_cross_architecture_delta_is_per_architecture():
    rows = []
    for rank in range(6):
        delta = 0.1 if rank in (0, 1, 5) else 0.08
        rows.append({"rank": rank, "within_mode_A_minus_B": {
            "true": [delta] * 92, "false": [0.0] * 92},
            "scores": {key: [delta] * 92 for key in probe.LABELS}})
    result = probe.cross_architecture(rows)
    assert result["true"]["max_5090_minus_4090_abs_nats"] == pytest.approx(0.02)
    assert result["false"]["max_5090_minus_4090_abs_nats"] == 0
    assert result["true"]["same_input_scores"]["A"][
        "max_5090_minus_4090_abs_nats"] == pytest.approx(0.02)


def test_mask_gate_rejects_each_false_arm_or_repeat_mismatch():
    archived = {"A": {"sliding_attention": [1], "full_attention": [2]},
                "B": {"sliding_attention": [3], "full_attention": [4]}}
    a_hash = probe.v2.ids_sha(archived["A"])
    b_hash = probe.v2.ids_sha(archived["B"])
    hashes = {"true_A": a_hash, "true_B": b_hash,
              "false_A": a_hash, "false_B": b_hash, "false_B_repeat": b_hash}
    assert probe.mask_relations(hashes, archived) == {
        "true_matches_v2": True, "false_matches_true_and_repeat": True}
    for label in ("false_A", "false_B", "false_B_repeat"):
        changed = {**hashes, label: "e" * 64}
        assert not probe.mask_relations(changed, archived)[
            "false_matches_true_and_repeat"]
    changed = {**hashes, "true_A": "e" * 64}
    assert not probe.mask_relations(changed, archived)["true_matches_v2"]


def test_cross_rank_permission_requires_every_repeat_and_mask_gate():
    rows = [{"rank": rank, "baseline_reproduced": True,
             "false_repeat_stable": True, "false_masks_match": True}
            for rank in range(6)]
    assert probe.interpretation_permission(rows)["cross_rank_interpretation_allowed"]
    for key, aggregate in (("baseline_reproduced", "all_rank_true_baseline_reproduced"),
                           ("false_repeat_stable", "all_rank_false_repeat_stable"),
                           ("false_masks_match", "all_rank_false_masks_match")):
        changed = [dict(row) for row in rows]
        changed[4][key] = False
        result = probe.interpretation_permission(changed)
        assert result[aggregate] is False
        assert result["cross_rank_interpretation_allowed"] is False
