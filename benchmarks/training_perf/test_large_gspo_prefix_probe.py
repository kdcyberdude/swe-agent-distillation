"""Prefix admission must detect cache/position/output divergence and stop early."""
import ast
import importlib.util
import inspect
from pathlib import Path
import sys

import pytest
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_prefix_probe as probe
from large_gspo_prefix_cache import copy_prefix


def cache():
    result = DynamicCache()
    result.layers = [DynamicSlidingWindowLayer(4), DynamicLayer()]
    values = torch.arange(2 * 7 * 8, dtype=torch.bfloat16).reshape(1, 2, 7, 8)
    for index in range(2):
        result.update(values + index, values + index + 1, index)
    return result


def test_all_cache_bytes_are_checked_and_first_failure_is_retained(tmp_path):
    with torch.no_grad():
        original = cache()
        expected = copy_prefix(torch, original, 'cpu')
        assert probe.compare_cache(torch, original, expected, tmp_path) == dict(
            exact=True, tensor_comparisons=5, layers=2)
        original.layers[-1].values[0, -1, -1, -1] += 1
        with pytest.raises(ValueError, match='layer1/values'):
            probe.compare_cache(torch, original, expected, tmp_path)
        failure = torch.load(tmp_path/'prefix-first-divergence.pt', weights_only=True)
        assert failure['layer'] == 1 and failure['name'] == 'values'
        assert not torch.equal(failure['actual'], failure['expected'])


def test_position_change_and_identical_nonfinite_outputs_cannot_pass(tmp_path):
    with torch.no_grad():
        original = cache()
        expected = copy_prefix(torch, original, 'cpu')
        original.layers[0].cumulative_length += 1
        with pytest.raises(ValueError, match='positions/mask'):
            probe.compare_cache(torch, original, expected, tmp_path)
        value = torch.tensor([float('inf')])
        with pytest.raises(ValueError, match='output bytes'):
            probe.compare_output(torch, value, value.clone(), tmp_path, 'nonfinite')
        assert (tmp_path/'nonfinite-first-divergence.pt').exists()


def test_actual_worker_keeps_original_admissions_and_returns_before_sampling(monkeypatch):
    monkeypatch.setenv('RL_BASELINE_REPO_ROOT', str(probe.parent.ROOT))
    monkeypatch.syspath_prepend(str(probe.parent.HERE/'rl_baselines'))
    path = probe.parent.HERE/'rl_baselines/native_qat.py'
    spec = importlib.util.spec_from_file_location('prefix_probe_native_worker', path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    changed = probe.render_worker(inspect.getsource(native.run))
    ast.parse(changed)
    start = changed.index('        from large_gspo_prefix_probe import actor_probe')
    stop = changed.index('        return 0', start)
    assert changed.index('qat_actor_representation_gate') < start
    assert changed.index('qat_fused_decode_gate') < start
    assert stop < changed.index('        for step in range(100000):')
    assert 'output, begin_decode, clear_decode)' in changed[start:stop]
    assert 'optimizer_updates=0' in changed[start:stop]
