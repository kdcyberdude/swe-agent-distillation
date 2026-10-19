"""Collector composition retains leases, image integrity and full-window guards."""
from pathlib import Path

import pytest
import torch

import small_sft62_all_rms_counters as candidate


def test_controller_uses_actual_recipe_and_preserves_collection_guards(tmp_path):
    source = candidate.controller_source()
    compile(source,'actual-counter-controller','exec')
    assert 'str(_WORKER)' in source and '"--resident-cache"' in source
    assert '"--snapshot-update17"' not in source and '"--fine-observer"' not in source
    assert 'pass_fds=fds' in source and 'CUDA_VISIBLE_DEVICES=uuids[rank]' in source
    assert 'all_windows_over_62_pct=report["all_windows_over_62_pct"]' in source
    assert 'time.sleep(15)' in source and 'all(process.poll() is None' in source
    function = candidate.configure(build=tmp_path,extension=tmp_path/'unused.so')
    assert function.__globals__['_WORKER'].name == 'small_sft62_all_rms_observed_worker.py'
    assert function.__globals__['BUILD'] == tmp_path
    assert not torch.cuda.is_initialized()


def test_original_byte_and_142event_constraints_are_retained():
    for screen in (False,True):
        source = candidate.reader_source(screen=screen)
        compile(source,'actual-counter-reader','exec')
        assert 'actual_event_completion_bounds' in source
        assert 'grouped_scope_size") == 1' in source
        if screen:
            assert '_prefix_records(records)' in source
            assert 'counter-image-before-final.bin' in source
            assert 'len(current) == 142' in source
        else:
            assert 'full_window_counter_coverage' in source and 'len(energy["windows"]) == 11' in source
            assert 'threshold_pct=62' in source and 'row["MFU_lower_pct"] > 62' in source


def test_existing_permission_is_read_only_and_denial_prevents_collection(monkeypatch):
    proof = candidate.capability()
    assert proof['readable'] and Path(proof['node']).is_char_device()
    monkeypatch.setattr(candidate.os,'access',lambda *args:False)
    with pytest.raises(PermissionError,match='do not retry'):
        candidate.capability()
    assert not torch.cuda.is_initialized()
