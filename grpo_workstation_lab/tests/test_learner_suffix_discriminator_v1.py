"""CPU contract tests for the frozen learner suffix discriminator."""
from pathlib import Path
import sys

import pytest
import torch

ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS))
import learner_suffix_discriminator_v1 as probe


def test_frozen_variants_change_future_only():
    case = probe.replay.validate_capture()
    variants = probe.plan(case)
    assert len(variants["A"]) == 1394
    assert len(variants["B"]) == len(variants["B_repeat"]) == len(variants["C"]) == 1485
    assert variants["B"] == variants["B_repeat"]
    assert variants["B"][:1394] == variants["C"][:1394] == variants["A"]
    assert variants["C"][1394:] == [100] * 91
    assert probe.ids_sha(variants["A"]) == "0e13e79d7e36d06f99214535fadcd6750ac36e6c5cbb3bca48951ee0c97a2bb2"


def test_comparator_requires_repeat_stability_and_original_failure():
    zero = [0.0] * 92
    a = zero.copy()
    a[7] = 0.1015
    scores = {"A": a, "B": zero, "B_repeat": zero, "C": zero}
    row = probe.compare(scores)
    assert row["branch"] == "length_or_dispatch_candidate"
    assert row["worst_original_action_index"] == 7
    assert row["v3_max_limit_unchanged"] == 0.1
    changed = zero.copy()
    changed[7] = -0.03
    assert probe.compare({**scores, "C": changed})["branch"] == "future_values_affect_shared_scores"
    noisy = zero.copy()
    noisy[7] = 3e-5
    assert probe.compare({**scores, "B_repeat": noisy})["branch"] == "repeat_unstable"
    assert probe.compare({**scores, "A": zero})["branch"] == "original_suffix_not_reproduced"


def test_atomic_receipt_does_not_replace_existing(tmp_path):
    path = tmp_path / "rank_0.json"
    probe.atomic_new_json(path, {"score": 1})
    original = path.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        probe.atomic_new_json(path, {"score": 2})
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".rank_0.json.*"))


def test_comparator_rejects_missing_or_nonfinite():
    values = {k: [0.0] * 92 for k in ("A", "B", "B_repeat", "C")}
    with pytest.raises(ValueError):
        probe.compare({**values, "C": [0.0] * 91})
    values["C"][0] = float("nan")
    with pytest.raises(ValueError):
        probe.compare(values)


def test_mask_receipts_distinguish_observed_from_inferred():
    implicit = probe.mask_row(None, 2, 4, "full_attention", torch, is_causal=True)
    assert implicit["row_sha256_kind"] == "inferred_from_observed_is_causal_not_tensor"
    assert implicit["future_allowed_count"] == 0
    mask = torch.zeros((1, 1, 4, 4), dtype=torch.bool)
    mask[0, 0, 2, :3] = True
    observed = probe.mask_row(mask, 2, 4, "sliding_attention", torch, is_causal=True)
    assert observed["row_sha256_kind"] == "observed_tensor_row"
    assert observed["allowed_count"] == 3
    mask[0, 0, 2, 3] = True
    with pytest.raises(ValueError, match="leaks future"):
        probe.mask_row(mask, 2, 4, "sliding_attention", torch, is_causal=True)


def test_phase_receipt_is_bound_and_create_only(tmp_path, monkeypatch):
    monkeypatch.setenv("INVOCATION_ID", "cpu-fixture")
    probe.phase_receipt(tmp_path, 0, "after_load", "a" * 64, probe.replay.UUIDS[0])
    import json
    load = json.loads((tmp_path / "phase_rank_0_after_load.json").read_text())
    assert load["phase"] == "after_load" and load["pid"] > 1
    assert load["start_ticks"] > 0 and load["monotonic_ns"] > 0
    assert load["score_array_sha256"] is None
    probe.phase_receipt(tmp_path, 0, "after_A", "a" * 64, probe.replay.UUIDS[0],
                        variant_sha="b" * 64, score_sha="c" * 64)
    forward = json.loads((tmp_path / "phase_rank_0_after_A.json").read_text())
    assert forward["variant_id_sha256"] == "b" * 64
    assert forward["score_array_sha256"] == "c" * 64
    with pytest.raises(ValueError, match="already exists"):
        probe.phase_receipt(tmp_path, 0, "after_A", "a" * 64, probe.replay.UUIDS[0],
                            variant_sha="b" * 64, score_sha="c" * 64)
