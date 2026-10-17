import inspect
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_profile as profile


def test_private_profile_factory_preserves_retained_runner():
    original = inspect.getsource(profile.base.make_rank_run)
    changed = profile.render_factory(original)
    assert '_profile_seams' in changed and '_profile=_profile' in changed
    restored = changed.replace('edits = edits + extra + _profile_seams', 'edits = edits + extra')
    restored = restored.replace(', _profile=_profile)', ')')
    assert restored == original
    with pytest.raises(AssertionError):
        profile.render_factory(changed)


def test_profiler_skips_warmup_and_other_ranks(tmp_path):
    selected = profile.Profile(dict(profile=dict(rank=2, update=1)), tmp_path)
    for rank, repetition in ((2, 0), (0, 1), (2, 2)):
        selected.start(dict(rank=rank, repetition=repetition))
        selected.stop({})
    assert selected.active is None and not list(tmp_path.iterdir())


def test_trace_processing_waits_until_rank_collectives_complete(tmp_path):
    selected = profile.Profile(dict(profile=dict(rank=2, update=1), source_sha256={}), tmp_path)
    events = []
    selected.active = SimpleNamespace(
        __exit__=lambda *args: events.append('stop'),
        export_chrome_trace=lambda *args: events.append('export'),
        key_averages=lambda **kwargs: [])
    selected.stop({})
    assert not events
    selected.finish()
    assert events == ['stop', 'export'] and selected.active is None


def test_attention_annotation_preserves_arguments_results_and_exceptions():
    calls = []
    class Region:
        def __init__(self, label):
            calls.append(label)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    result = object()
    def forward(*args):
        calls.append(args)
        return result
    def vjp(*args):
        raise ValueError('native failure')
    core = SimpleNamespace(forward=forward, vjp=vjp)
    provider = SimpleNamespace(create=lambda torch, **kwargs: core, LENGTHS=(32140,))
    torch = SimpleNamespace(profiler=SimpleNamespace(record_function=Region))
    annotated = profile.provider_with_labels(provider)
    assert annotated.LENGTHS is provider.LENGTHS
    wrapped = annotated.create(torch, enabled=True)
    assert wrapped.forward('q', 'k', 'v', None) is result
    assert calls == ['sft/attention/global/forward', ('q', 'k', 'v', None)]
    with pytest.raises(ValueError, match='native failure'):
        wrapped.vjp('q', 'k', 'v', 'go', 1024)
    assert calls[-1] == 'sft/attention/local/vjp'
