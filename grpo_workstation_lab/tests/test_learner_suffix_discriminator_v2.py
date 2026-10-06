"""CPU-only equivalence and durable score-receipt tests for suffix V2."""
import json
from pathlib import Path
import sys

import pytest

ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS))
import learner_suffix_discriminator_v1 as v1
import learner_suffix_discriminator_v2 as v2


def fixture_scores():
    return [-float(i) / 100 for i in range(v2.SHARED_COUNT)]


def test_frozen_v1_construction_and_decision_equivalence():
    case = v2.replay.validate_capture()
    assert v2.plan(case) == v1.plan(case)
    variants = v2.plan(case)
    assert {label: v2.ids_sha(ids) for label, ids in variants.items()} == {
        "A": "0e13e79d7e36d06f99214535fadcd6750ac36e6c5cbb3bca48951ee0c97a2bb2",
        "B": "48392ec810379e49c2ee67d5d73cd1ab49c4b2b41635f45273393092fb3ab2e4",
        "B_repeat": "48392ec810379e49c2ee67d5d73cd1ab49c4b2b41635f45273393092fb3ab2e4",
        "C": "e3077903f9a20d405fafd8c28345cf0f6994dea7d8855fe03702f2b833e7ecc2",
    }
    assert (v2.PREFIX_LENGTH, v2.FULL_LENGTH, v2.SHARED_COUNT,
            v2.REPEAT_MAX_NATS, v2.FUTURE_MULTIPLE) == (
            v1.PREFIX_LENGTH, v1.FULL_LENGTH, v1.SHARED_COUNT,
            v1.REPEAT_MAX_NATS, v1.FUTURE_MULTIPLE)
    rows = {label: fixture_scores() for label in variants}
    assert v2.compare(rows) == v1.compare(rows)


def test_score_receipt_precedes_and_binds_phase_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("INVOCATION_ID", "cpu-fixture")
    scores = fixture_scores()
    score_sha = v2.phase_scores_receipt(tmp_path, 0, "A", "a" * 64,
                                        v2.replay.UUIDS[0], "b" * 64, scores)
    score_path = tmp_path / "phase_scores_rank_0_A.json"
    marker_path = tmp_path / "phase_rank_0_after_A.json"
    assert score_path.exists() and not marker_path.exists()
    with pytest.raises(ValueError, match="already exists"):
        v2.phase_scores_receipt(tmp_path, 0, "A", "a" * 64,
                                v2.replay.UUIDS[0], "b" * 64, scores)
    v2.phase_receipt(tmp_path, 0, "after_A", "a" * 64, v2.replay.UUIDS[0],
                     variant_sha="b" * 64, score_sha=score_sha)
    row = json.loads(score_path.read_text())
    marker = json.loads(marker_path.read_text())
    assert row["scores"] == scores and len(row["scores"]) == 92
    assert row["score_array_sha256"] == marker["score_array_sha256"] == v2.ids_sha(scores)
    assert row["variant_id_sha256"] == marker["variant_id_sha256"]
    assert all(row[key] == marker[key] for key in (
        "experiment_id", "rank", "pid", "start_ticks", "invocation_id",
        "manifest_sha256", "gpu_uuid"))
    assert row["monotonic_ns"] <= marker["monotonic_ns"]


def test_marker_requires_durable_matching_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("INVOCATION_ID", "cpu-fixture")
    scores = fixture_scores()
    with pytest.raises(ValueError, match="scores missing"):
        v2.phase_receipt(tmp_path, 0, "after_B", "a" * 64,
                         v2.replay.UUIDS[0], variant_sha="b" * 64,
                         score_sha=v2.ids_sha(scores))
    assert not (tmp_path / "phase_rank_0_after_B.json").exists()
    v2.phase_scores_receipt(tmp_path, 0, "B", "a" * 64,
                            v2.replay.UUIDS[0], "b" * 64, scores)
    with pytest.raises(ValueError, match="linkage differs"):
        v2.phase_receipt(tmp_path, 0, "after_B", "a" * 64,
                         v2.replay.UUIDS[0], variant_sha="c" * 64,
                         score_sha=v2.ids_sha(scores))
    assert not (tmp_path / "phase_rank_0_after_B.json").exists()


def test_score_write_failure_never_creates_phase_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("INVOCATION_ID", "cpu-fixture")
    def fail_write(path, row):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(v2, "atomic_new_json", fail_write)
    with pytest.raises(OSError, match="No space left"):
        v2.phase_scores_receipt(tmp_path, 0, "C", "a" * 64,
                                v2.replay.UUIDS[0], "b" * 64, fixture_scores())
    assert not (tmp_path / "phase_scores_rank_0_C.json").exists()
    assert not (tmp_path / "phase_rank_0_after_C.json").exists()


def test_marker_write_failure_preserves_durable_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("INVOCATION_ID", "cpu-fixture")
    scores = fixture_scores()
    score_sha = v2.phase_scores_receipt(tmp_path, 0, "C", "a" * 64,
                                        v2.replay.UUIDS[0], "b" * 64, scores)
    score_path = tmp_path / "phase_scores_rank_0_C.json"
    original = score_path.read_bytes()
    real_write = v2.atomic_new_json
    def fail_marker(path, row):
        if path.name == "phase_rank_0_after_C.json":
            raise OSError(28, "No space left on device")
        return real_write(path, row)
    monkeypatch.setattr(v2, "atomic_new_json", fail_marker)
    with pytest.raises(OSError, match="No space left"):
        v2.phase_receipt(tmp_path, 0, "after_C", "a" * 64,
                         v2.replay.UUIDS[0], variant_sha="b" * 64,
                         score_sha=score_sha)
    assert score_path.read_bytes() == original
    assert not (tmp_path / "phase_rank_0_after_C.json").exists()


def test_score_receipt_rejects_nonfinite_or_wrong_length(tmp_path, monkeypatch):
    monkeypatch.setenv("INVOCATION_ID", "cpu-fixture")
    scores = fixture_scores()
    with pytest.raises(ValueError, match="92 finite"):
        v2.phase_scores_receipt(tmp_path, 0, "B_repeat", "a" * 64,
                                v2.replay.UUIDS[0], "b" * 64, scores[:-1])
    scores[0] = float("nan")
    with pytest.raises(ValueError, match="92 finite"):
        v2.phase_scores_receipt(tmp_path, 0, "B_repeat", "a" * 64,
                                v2.replay.UUIDS[0], "b" * 64, scores)
