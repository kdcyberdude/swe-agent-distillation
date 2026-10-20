from pathlib import Path
from types import SimpleNamespace

import pytest

import small_sft62_frost_attention as candidate
import small_sft62_frost_binding as binding
import small_sft62_frost_model as model
import small_sft62_frost_bracket as bracket


@pytest.mark.parametrize('capability', [8, 12])
def test_only_primal_changes_backward_and_private_storage_owner_preserved(monkeypatch, capability):
    dynamic = {}
    exec(compile("def native(*args, **kwargs):\n    return 'native'\n", '<dynamic-native>', 'exec'), dynamic)
    stream = SimpleNamespace(forward=dynamic['native'], SOURCE='original BF16/F32 kernel')
    def primal(q, k, v):
        return stream.forward(torch, q, k, v, tile=64, columns=64, warps=8)
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda:(capability, 0)))
    backward = object(); attention = object(); vjp = object()
    result = SimpleNamespace(forward=primal, backward=backward, vjp=vjp, attention=attention, proof={})
    monkeypatch.setattr(candidate.current, 'build', lambda t, **kwargs:result)
    monkeypatch.setattr(candidate.candidate, 'forward', lambda *args:'vendor')
    actual = candidate.build(torch, column_output=False, register=True)
    assert actual.backward is backward and actual.vjp is vjp and actual.attention is attention
    assert actual.forward(None, None, None) == ('vendor' if capability == 12 else 'native')
    assert actual.proof['FROST_primal']['calls'] == (1 if capability == 12 else 0)
    assert binding.create.__globals__['provider'] is candidate
    assert 'small_sft_compressed_mlp_scratch_binding' in binding.create.__code__.co_names


def test_current_worker_and_complete_model_bracket_only_change_primal_provider():
    text = Path(model.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    assert model.rewrite(text).replace("'../small_sft62_frost_binding.py'",
        "'../small_sft_compressed_mlp_scratch_binding.py'", 1) == model.parent.rewrite(text)
    compile(model.source(), 'primal_model', 'exec')
    compile(bracket.source(), 'primal_bracket', 'exec')
