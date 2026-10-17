"""Native actor diagnostic boundary and canonical mask admission; CPU only."""
import ast
import importlib.util
import inspect
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_actor_prefill_probe as probe


def test_actual_mask_keeps_the_window_edge_and_rejects_a_future_key():
    positions = torch.arange(1037)
    mask = ((positions[None, :] <= positions[:, None]) &
            (positions[None, :] > positions[:, None]-1024))[None, None]
    probe.require_local_mask(torch, mask, 1037)
    mask[0, 0, 512, 513] = True
    with pytest.raises(ValueError, match='canonical1024'):
        probe.require_local_mask(torch, mask, 1037)


def test_diagnostic_returns_before_original_sampling_or_learning(monkeypatch):
    monkeypatch.setenv('RL_BASELINE_REPO_ROOT', str(probe.ROOT))
    monkeypatch.syspath_prepend(str(probe.HERE/'rl_baselines'))
    path = probe.HERE/'rl_baselines/native_qat.py'
    spec = importlib.util.spec_from_file_location('actor_prefill_native', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    changed = probe.render_worker(inspect.getsource(module.run))
    ast.parse(changed)
    start = changed.index('        actor_probe(')
    stop = changed.index('        return 0', start)
    assert stop < changed.index('        for step in range(100000):')
    assert changed.index('qat_actor_representation_gate') < start
    assert changed.index('qat_fused_decode_gate') < start
    assert 'candidate_outputs_used_by_model=False' in inspect.getsource(probe.actor_probe)
    assert 'optimizer_updates=0' in changed[start:stop]
