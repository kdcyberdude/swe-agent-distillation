"""Native cursor/slot and full60 grouped-forward CPU regressions."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_group1 as trial


class Backend:
    def __init__(self):
        self.gathers = []
        self.retired = []

    def drain(self): pass
    def check_peak(self): pass
    def clear_prepared(self): pass
    def check_input(self, row): assert row['slot'] == row['layer'] % 4
    def gather(self, row): self.gathers.append((row['layer'], row['slot'], row['epoch']))
    def make_ready(self, row): pass
    def select(self, layer, row): assert layer == row['layer']
    def lease(self, layer, row): assert row['input_ready']
    def end_lease(self, layer, row): pass
    def validate(self, row): assert row['consumers_complete']
    def retire(self, row): self.retired.append(dict(row))
    def retain_after_failure(self, error): pytest.fail(str(error))


def test_all120_native_windows_preserve_slots_and_complete_vjps():
    cursor = trial.load('cursor')
    backend = Backend()
    weights = cursor.GroupWeights(backend, lambda event, error=None: error is None, enabled=True)
    assert len(weights.cursor.windows) == 120
    for start in range(60):
        weights.begin('forward', start)
        weights.enter_layer(start)
        weights.retire()
    layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(60)]
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=layers))
    original = weights.recompute
    with trial.decoder_binding(policy, weights) as stats:
        assert all(not layer.gradient_checkpointing for layer in layers)
        for start in reversed(range(60)):
            weights.begin('backward', start)
            with weights.recompute():
                weights.enter_layer(start)
            with weights.vjp(start):
                assert weights.cursor.layers == [start]
            weights.backward_complete()
            weights.retire()
    assert weights.recompute == original
    assert all(layer.gradient_checkpointing for layer in layers)
    assert stats == dict(group_size=1, saved_decoder_entries=60, arithmetic_changed=False, restored=True)
    assert len(backend.gathers) == len(backend.retired) == weights.cursor.index == 120
    assert not weights.rows and weights.cursor.window is None
    assert [x[0] for x in backend.gathers] == [*range(60), *reversed(range(60))]
    scheduler = trial.load('scheduler')
    assert scheduler.STARTS == tuple(range(60))


def test_actual_grouped_forward_visits_every_layer_once_and_rejects_mixed_flags():
    from transformers.models.gemma4 import modeling_gemma4
    path = trial.resident.RESEARCH/'sft31-32k-context-resume-20261011-grouped-native-forward-v1.py'
    calls, groups = [], []

    def checkpoint(function, hidden, start, *, use_reentrant, early_stop):
        assert use_reentrant is False and early_stop is False
        groups.append(start)
        return function(hidden, start)

    namespace = {**vars(modeling_gemma4), '_sft32k_checkpoint': checkpoint}
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    forward = trial.grouped_forward(namespace['forward'])

    class Decoder(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index, self.gradient_checkpointing = index, False

        def forward(self, hidden, per_layer, **kwargs):
            calls.append(self.index)
            return hidden + self.index + 1

    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Embedding(32, 2)
    model.hidden_size_per_layer_input = 0
    model.config = SimpleNamespace(num_hidden_layers=60, num_kv_shared_layers=0,
                                   layer_types=['sliding_attention']*60)
    model.unique_layer_types = ('sliding_attention',)
    model.rotary_emb = lambda *args: None
    model.layers = torch.nn.ModuleList(Decoder(i) for i in range(60))
    model.norm = torch.nn.Identity()
    ids = torch.tensor([[1, 2]])
    result = forward(model, input_ids=ids, attention_mask={'sliding_attention':None}, use_cache=False)
    assert calls == groups == list(range(60))
    expected = model.embed_tokens(ids)
    for index in range(60):
        expected = expected + index + 1
    assert torch.equal(result.last_hidden_state, expected)
    model.layers[0].gradient_checkpointing = True
    with pytest.raises(ValueError, match='Exact native60'):
        forward(model, input_ids=ids, attention_mask={'sliding_attention':None}, use_cache=False)


def test_source_seams_reject_unexpected_native_change():
    with pytest.raises(ValueError, match='seam changed'):
        trial.rewrite('changed upstream source', [('native original', 'single-layer', 1)])
