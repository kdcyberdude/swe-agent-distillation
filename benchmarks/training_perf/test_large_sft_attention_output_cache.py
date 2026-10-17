import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_attention_output_cache as cache
from benchmarks.training_perf import large_sft_attention_output_cache_run as worker


def state(torch,monkeypatch):
    monkeypatch.setattr(cache,'REPORTS',[])
    owner = SimpleNamespace(device=SimpleNamespace(index=0),native=SimpleNamespace(_native_forward=None))
    weights = SimpleNamespace(backend=SimpleNamespace(owner=owner),cursor=SimpleNamespace(stage='recompute'))
    return cache.Cache(torch,weights,dict(operation=dict(actual_tokens=[4]*6)))


def test_actual_HF_output_has_only_the_guarded_projection_consumer():
    path = Path(worker.base.ROOT)/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
    tree = ast.parse(path.read_text())
    cls = next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='Gemma4TextAttention')
    forward = next(f for f in cls.body if isinstance(f,ast.FunctionDef) and f.name=='forward')
    source = ast.get_source_segment(path.read_text(),forward)
    cache.validate_attention_source(source)
    with pytest.raises(AssertionError):cache.validate_attention_source(source.replace('return attn_output, attn_weights','return attn_output + 1, attn_weights'))
    assert worker.group1.__name__.endswith('large_sft_group1_run')
    assert worker.composed.__name__.endswith('large_sft_native_backward_kv_run')


def test_warm_projection_compares_every_bit_before_skipping_native_forward(monkeypatch):
    import torch
    torch.manual_seed(7)
    current = state(torch,monkeypatch)
    current.layer = 5
    inputs = torch.randn(1,4,8,dtype=torch.bfloat16)
    weight = torch.randn(5376,8,dtype=torch.bfloat16)
    current.original_native = lambda value,spec:torch.nn.functional.linear(value,weight)
    current.active_O = torch.nn.functional.linear(inputs,weight)
    spec = dict(stem='toy.o_proj',layer=5,shape=(5376,8))
    pieces = [current.projection(part,spec) for part in inputs.split(2,dim=1)]
    assert torch.equal(torch.cat(pieces,dim=1).view(torch.int16),current.active_O.view(torch.int16))
    assert current.stats['warm_O_elements_checked'] == 4*5376
    current.row_offset = 0
    current.active_O[0,0,0] += 2
    with pytest.raises(AssertionError,match='Warm cached O'):current.projection(inputs[:,:2],spec)


def test_measured_projection_preserves_original_frozen_autograd_with_zero_input(monkeypatch):
    import torch
    torch.manual_seed(8)
    current = state(torch,monkeypatch)
    current.objective,current.layer = 1,5
    original_owner = worker.base.load(worker.base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','cache_projection_CPU_owner')
    weight = torch.randn(5376,8,dtype=torch.bfloat16)
    inputs = torch.randn(1,4,8,dtype=torch.bfloat16)
    go = torch.randn(1,4,5376,dtype=torch.bfloat16)
    current.active_O = torch.nn.functional.linear(inputs,weight)
    current.original_native = lambda *args:pytest.fail('Measured replay must skip native O forward')
    native = SimpleNamespace(_native_forward=current.projection)
    owner = SimpleNamespace(torch=torch,native=native,validate=lambda spec:None,generation=7,
        device=torch.device('cpu'),raw=lambda *args:(None,None),decode_weight=lambda *args:weight)
    function = original_owner.owner_function(owner)
    monkeypatch.setattr(torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction',False)
    placeholder = torch.zeros_like(inputs,requires_grad=True)
    spec = dict(stem='toy.o_proj',layer=5,shape=(5376,8))
    output = torch.cat([function.apply(part,spec) for part in placeholder.split(2,dim=1)],dim=1)
    gradient, = torch.autograd.grad(output,placeholder,go)
    assert torch.equal(output.view(torch.int16),current.active_O.view(torch.int16))
    assert torch.equal(gradient.view(torch.int16),(go@weight).view(torch.int16))
    assert current.stats['native_O_forward_skips'] == 2


def test_CPU_budget_rejected_before_allocating_a_slab(monkeypatch):
    import torch
    current = state(torch,monkeypatch)
    monkeypatch.setattr(cache.codec,'encode',lambda *args:(SimpleNamespace(numel=lambda:cache.CPU_LIMIT+1),{}))
    monkeypatch.setattr(current.pool,'store',lambda *args:pytest.fail('Must reject before pinned allocation'))
    with torch.no_grad(),pytest.raises(AssertionError,match='pinned-slab cap'):
        current.put(5,torch.zeros(1,4,5376,dtype=torch.bfloat16))


def test_core_placeholder_is_validated_and_only_used_for_measured_recompute(monkeypatch):
    import torch
    current = state(torch,monkeypatch)
    current.objective,current.layer = 1,5
    current.entries[5] = object()
    monkeypatch.setattr(cache,'ACTIVE',current)
    calls = []
    core = SimpleNamespace(forward=lambda *args:'original',validate=lambda *args,**kwargs:calls.append('validate'))
    provider = cache.wrap_provider(SimpleNamespace(create=lambda *args,**kwargs:core))
    created = provider.create(torch,enabled=True)
    q = torch.randn(1,2,4,8,dtype=torch.bfloat16)
    result = created.forward(q,q,q,None)
    assert result.shape == (1,4,2,8) and result.count_nonzero()==0
    assert calls == ['validate'] and current.stats['core_forward_skips'] == 1
    current.objective = 0
    assert created.forward(q,q,q,None) == 'original'
