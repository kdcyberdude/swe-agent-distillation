from contextlib import contextmanager
import inspect
from types import SimpleNamespace
import torch
from benchmarks.training_perf import large_sft_group2_noflush_run as candidate


def test_only_inactive_allocator_flush_is_disabled_and_cursor_hooks_restore(monkeypatch):
    saved = candidate.parent.parent.parent.group2.storage.saved
    binding = candidate.retained_binding(tuple(range(60)))
    before = inspect.getsource(saved.binding)
    after = inspect.getsource(binding)
    assert after.replace('if False and next', 'if next') == before
    events = []
    @contextmanager
    def recompute():
        events.append('enter')
        yield
        events.append('exit')
    weights = SimpleNamespace(recompute=recompute, cursor=SimpleNamespace(window=('backward', 0), stage='recompute'),
        failed=False, enter_layer=lambda index: events.append(index))
    layers = [SimpleNamespace(gradient_checkpointing=True, forward=lambda x: x * 2) for _ in range(60)]
    original = [layer.forward for layer in layers]
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: events.append('flush'))
    with binding(SimpleNamespace(text_model=SimpleNamespace(layers=layers)), weights, enabled=True) as stats:
        with weights.recompute():
            result = layers[0].forward(torch.ones(1, requires_grad=True))
        weights.cursor.stage = 'inner_backward'
        result.sum().backward()
    assert events == ['enter', 'exit', 0]
    assert stats['restored'] and stats['inactive_cache_flushes'] == 0 and stats['saved_tail_entries'] == 1
    assert weights.recompute is recompute
    assert all(layer.forward is old and layer.gradient_checkpointing for layer, old in zip(layers, original))


def test_worker_keeps_source_inverse(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK', '2')
    run = candidate.make_run(dict(norm_native_reductions=False,
        saved_decoders_per_group={str(i): 2 for i in range(6)}), SimpleNamespace(), object())
    assert run.sft600_source_inverse_verified
