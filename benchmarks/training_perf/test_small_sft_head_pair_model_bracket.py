"""Retained failure cannot qualify; controller retains original cutoff/screens."""
from pathlib import Path

import pytest

import small_sft_head_pair_model_bracket as candidate


def test_controller_swaps_only_candidate_worker_and_retains_original_screens():
    source = candidate.controller(Path(candidate.parent.__file__).read_text())
    compile(source,'head-pair-bracket','exec')
    assert "'small_sft_head_pair_model_run.py' if cached else 'small_sft_residual_rms_model_run.py'" in source
    assert "delta <= .05" in source and 'saving >= FLOOR_SECONDS' in source
    assert "name == 'after'" in source and "cohorts[0]['mean_update_seconds']-cohorts[1]['mean_update_seconds'] < FLOOR_SECONDS" in source
    assert 'all(row[\'matched\'] == cohorts[0][\'matched\']' in source


def test_actual_completed_math_but_failed_teardown_is_rejected(monkeypatch):
    root = Path(candidate.__file__).resolve().parents[2]
    folder = root/'benchmarks/results/training_perf/small_sft70_20261016/head-pair-model-gate-GPU-v1'
    # Isolate the added transport gate. The parent inspector separately checks
    # all native seven-update state/cache/objective/gradient metadata.
    monkeypatch.setattr(candidate.parent,'inspect',lambda *args,**kwargs:dict(ranks=[{} for _ in range(6)]))
    with pytest.raises(AssertionError):candidate.inspect(folder,cached=True)
