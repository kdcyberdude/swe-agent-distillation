"""Duration instrumentation must leave the maintained training source reversible."""
import inspect
import json
import pytest

from benchmarks.training_perf.sft_small_comparison import native


def test_native_source_seams():
    base=native.base
    function=base.load(base.HERE/'sft.py','small_comparison_test_source').main
    transformed=native.render(function,[
        ('        start = energy.snapshot()\n','        _observe(torch, dist, parameters, parameter_names, args.output, rank, repetition, None)\n        start = energy.snapshot()\n'),
        ('    if varying:\n        for hook in hooks:\n','        if _observe(torch, dist, parameters, parameter_names, args.output, rank, repetition, start, stop):\n            break\n    args.repeats = len(rows) - 1\n    if varying:\n        for hook in hooks:\n')],{'_observe':native.observe})
    assert transformed.__name__==function.__name__
    assert inspect.signature(transformed)==inspect.signature(function)


def test_changed_source_fails_closed():
    with pytest.raises(ValueError,match='Unique instrumentation'):
        native.render(native.base.main,[('missing-seam','change')])


def test_small_fixture_contract():
    value=json.loads(native.base.INPUTS.read_text())
    assert native.base.sha(native.base.INPUTS)==native.base.INPUTS_SHA256
    assert [len(r['input_ids']) for r in value['examples']]==native.base.TOKENS
    assert sum(len(r['input_ids'])-r['loss_start'] for r in value['examples'])==2027
    assert all(32000<len(r['input_ids'])<=32768 for r in value['examples'])


def test_response_head_and_all_input_gradients_match_fp64_cross_entropy():
    import ast
    import torch
    root=native.HERE.parents[2]
    source=(root/'benchmarks/resum_training.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='selected_logprobs')
    scope={};exec('from typing import Any\n'+ast.get_source_segment(source,node),scope)
    generator=torch.Generator().manual_seed(42)
    states=torch.randn(7,5,dtype=torch.float64,generator=generator,requires_grad=True)
    weight=torch.randn(11,5,dtype=torch.float64,generator=generator,requires_grad=True)
    ids=torch.tensor([0,1,2,3,4,5,6]);positions=torch.tensor([4,5,6])
    head=lambda value:value@weight.T
    loss=-scope['selected_logprobs'](states,head,ids,positions,chunk_size=2,softcap=30.).sum()/3
    actual=torch.autograd.grad(loss,(states,weight))
    logits=30*torch.tanh((states[positions-1]@weight.T)/30)
    expected=torch.nn.functional.cross_entropy(logits,ids[positions])
    reference=torch.autograd.grad(expected,(states,weight))
    # The retained head intentionally casts logits to FP32. This small11-way
    # reference allows1e-6 for FP32 softcap/log-softmax rounding, prospectively.
    torch.testing.assert_close(loss.double(),expected,rtol=1e-6,atol=1e-6)
    for a,b in zip(actual,reference,strict=True):
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
