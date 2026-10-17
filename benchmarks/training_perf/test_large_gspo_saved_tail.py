"""GSPO saved-tail composition checks; no CUDA/model loading."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_saved_tail as candidate


def test_only_retained_single_update_is_admitted():
    for plan in ({}, dict(saved_tail=True, resident_learner=True, replay_groups=['x'],
                         mode='sustained'),
                 dict(saved_tail=True, resident_learner=True, replay_groups=['x'],
                      mode='pilot', pilot_updates=1, qat_actor_inference=True)):
        with pytest.raises(ValueError, match='retained-group'):
            candidate.run(plan, None)


def test_scope_restores_saved_layers_after_checkpoint_completion(monkeypatch):
    active = []
    audit = {}
    @contextmanager
    def tail_binding(policy, weights, *, enabled):
        assert enabled
        stats = dict(saved_tail_entries=0)
        active.append('tail')
        try:
            yield stats
            stats['saved_tail_entries'] = 15
        finally:
            stats['restored'] = True
            active.pop()
    checkpoint = object()
    @contextmanager
    def original(*args, **kwargs):
        assert active == ['tail']
        yield checkpoint
        assert active == ['tail']
    monkeypatch.setattr(candidate.tail, 'binding', tail_binding)
    monkeypatch.setattr(candidate.tail, 'grouped_forward', lambda value: ('saved', value))
    scheduler = SimpleNamespace(scope=original)
    policy = SimpleNamespace(_gspo_resident=SimpleNamespace(grouped_forward='native',
                             modules={'scheduler': scheduler}))
    candidate.install_tail(policy, audit)
    assert policy._gspo_resident.grouped_forward == ('saved', 'native')
    with scheduler.scope(policy, None, None, None, None, None, enabled=True) as actual:
        assert actual is checkpoint and active == ['tail']
    assert not active
    assert audit['gspo_saved_tail'] == [dict(saved_tail_entries=15, restored=True)]


def test_actual_grouped_source_changes_only_checkpoint_flag_admission():
    import inspect
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    path = candidate.HERE / 'research/sft31-32k-context-resume-20261011-grouped-native-forward-v1.py'
    namespace = dict(vars(gemma))
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    original = inspect.getsource(namespace['forward'])
    changed = inspect.getsource(candidate.tail.grouped_forward(namespace['forward']))
    assert changed.replace(candidate.tail.GUARD_AFTER, candidate.tail.GUARD_BEFORE, 1) == original


def test_replay_readout_rejects_unrelated_runtime_changes():
    from large_gspo_replay_compare import source_comparison
    control = dict(source_sha256={'/old/large_gspo_run.py': 'same',
                                 '/old/large_gspo_prepare.py': 'old'})
    changed = dict(source_sha256={'/new/large_gspo_run.py': 'same',
        '/new/large_gspo_prepare.py': 'new', '/new/large_gspo_saved_tail.py': 'tail',
        '/new/large_sft_tail_checkpoint.py': 'binding'})
    assert source_comparison(control, changed)['changed_common'] == ['large_gspo_prepare.py']
    changed['source_sha256']['/new/large_gspo_run.py'] = 'different objective'
    with pytest.raises(ValueError, match='Unexpected runtime'):
        source_comparison(control, changed)
