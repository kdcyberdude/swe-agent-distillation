"""All-six selection and restoration; original objective/caps/screens unchanged."""
import ast
from types import SimpleNamespace

import pytest
import torch

import small_sft62_all_rms_binding as binding
import small_sft62_all_rms_model as model
import small_sft62_all_rms_bracket as bracket
from test_small_sft_residual_rms_binding import native_source,operation


def test_all_six_binding_and_failure_restore(monkeypatch):
    source = native_source()
    namespace = dict(torch=torch,Cache=object)
    exec(compile(source,'actual-decoder','exec'),namespace)
    class Layer:pass
    Layer.forward = namespace['forward']
    original = Layer.forward
    monkeypatch.setattr(binding.original.inspect,'getsource',lambda _:source)
    monkeypatch.setattr(binding.original.candidate,'create',lambda torch,enabled:operation)
    for rank in range(6):
        with binding.binding(torch,SimpleNamespace(Gemma4TextDecoderLayer=Layer),rank=rank) as state:
            assert state['enabled'] and not state['root_pre_attention_fused']
            assert Layer.forward is not original
        assert state['restored'] and Layer.forward is original
    with pytest.raises(RuntimeError,match='partial'):
        with binding.binding(torch,SimpleNamespace(Gemma4TextDecoderLayer=Layer),rank=0):
            raise RuntimeError('partial')
    assert Layer.forward is original and not torch.cuda.is_initialized()


def test_worker_and_bracket_preserve_original_scope():
    ast.parse(model.source()); text = bracket.source();ast.parse(text)
    assert 'fused and source' not in text
    assert '(23 if source else 30)*2**30' in text
    assert 'delta<=.05' in text and 'FLOOR_SECONDS = .037289' in text
    assert 'UPDATES = 7' in text and 'torchrun' in text
    assert 'small_sft62_all_rms_binding as residual_rms' in model.source()
