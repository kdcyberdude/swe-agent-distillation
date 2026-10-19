import inspect
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from benchmarks.training_perf import large_sft_activation_storage as storage
from benchmarks.training_perf import large_sft_activation_run as worker
from benchmarks.training_perf import test_large_sft_mlp_vjp_replay as mlp_tests


def test_mlp_no_cache_matches_original_chunked_bf16_vjp(monkeypatch):
    monkeypatch.setattr(mlp_tests.candidate, 'binding', storage.mlp_binding)
    mlp_tests.test_binding_resolves_checkpoint_inputs_before_omitting_unused_linear_values()


def load(name):
    path=Path(__file__).parent/'research'/name
    spec=importlib.util.spec_from_file_location('activation_test_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('count',[3,4])
def test_saved_decoder_graphs_preserve_group_cursor_and_bf16_gradients(count,monkeypatch):
    cursor=load('sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py')
    torch.manual_seed(21)
    matrices=[torch.randn(16,16,dtype=torch.bfloat16).requires_grad_() for _ in range(4)]
    inputs=torch.randn(1,13,16,dtype=torch.bfloat16); incoming=torch.randn_like(inputs)
    baseline_x=inputs.detach().requires_grad_(); baseline=baseline_x
    for matrix in matrices:
        baseline=checkpoint(lambda x,w=matrix:x+(x@w).tanh(),baseline,use_reentrant=False)
    expected=torch.autograd.grad(baseline,(baseline_x,*matrices),incoming)
    backend=SimpleNamespace(**{k:(lambda *a:None) for k in ('drain','check_input','gather','make_ready',
        'check_peak','select','lease','end_lease','clear_prepared','retire','validate','retain_after_failure')})
    weights=cursor.GroupWeights(backend,lambda *a:None,enabled=True)
    weights.cursor.windows=(('forward',4),('backward',4))
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    class Layer(torch.nn.Module):
        def __init__(self,index):
            super().__init__();self.index=index;self.gradient_checkpointing=True
        def forward(self,x):
            weights.enter_layer(self.index)
            return x+(x@matrices[self.index-4]).tanh()
    layers=[Layer(i) for i in range(60)]
    def group(x):
        for layer in layers[4:8]:
            x=checkpoint(layer,x,use_reentrant=False) if layer.gradient_checkpointing else layer(x)
        return x
    def visit(g,index):
        with weights.vjp(index):return g
    handles=[m.register_hook(lambda g,i=i:visit(g,i+4)) for i,m in enumerate(matrices)]
    provider=storage.saved_provider(storage.selection(2,count))
    with provider.binding(SimpleNamespace(text_model=SimpleNamespace(layers=layers)),weights,enabled=True) as stats:
        weights.begin('forward',4)
        with torch.no_grad():group(inputs)
        weights.retire();weights.begin('backward',4)
        x=inputs.detach().requires_grad_()
        with set_checkpoint_early_stop(False):
            with weights.recompute():result=group(x)
            actual=torch.autograd.grad(result,(x,*matrices),incoming)
        assert weights.cursor.layers==[7,6,5,4]
        weights.backward_complete();weights.retire()
    for handle in handles:handle.remove()
    assert stats['saved_tail_entries']==count and stats['restored']
    torch.testing.assert_close(result,baseline,rtol=0,atol=0)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert all(layer.gradient_checkpointing for layer in layers)


def test_cpu_boundary_scope_is_only_at_native_group_apply():
    scheduler=load('grpo-fullcycle-large-default-20261011-fullmodel-v1.py')
    original=inspect.getsource(scheduler.checkpoint_function)
    storage.offload_scheduler(scheduler)
    assert inspect.getsource(scheduler.checkpoint_function).count('save_on_cpu') == 1
    code=scheduler.checkpoint_function.__code__
    checkpoint_code=next(c for c in code.co_consts if isinstance(c,type(code)) and c.co_name=='checkpoint')
    assert 'save_on_cpu' in checkpoint_code.co_names
    assert original.count('save_on_cpu')==0
    for count in (3,4):
        indices=storage.selection(2,count)
        assert sum(i%6==5 for i in indices)==10
        assert len(indices)==15*count


def test_worker_composes_exact_source_seams(monkeypatch):
    for rank in (0,2):
        monkeypatch.setenv('LOCAL_RANK',str(rank))
        function=worker.make_run(dict(norm_native_reductions=False,
            saved_decoders_per_group={str(i):4 if i in (0,1,5) else 3 for i in range(6)}),SimpleNamespace(),object())
        assert function.sft600_source_inverse_verified


def test_temporary_head_tensor_preserves_bf16_values_and_checkpoint_vjp():
    torch.manual_seed(42)
    head=torch.nn.Linear(16,64,bias=False).bfloat16().requires_grad_(False)
    inputs=torch.randn(13,16,dtype=torch.bfloat16).requires_grad_()
    incoming=torch.randn(13,64,dtype=torch.bfloat16)
    expected=head(inputs);dx,=torch.autograd.grad(expected,inputs,incoming)
    original=head.forward;stats={'head_transfers':0}
    head.forward=storage.head_forward(torch,head,stats)
    result=checkpoint(head,inputs,use_reentrant=False)
    gradient,=torch.autograd.grad(result,inputs,incoming)
    torch.testing.assert_close(result,expected,rtol=0,atol=0)
    torch.testing.assert_close(gradient,dx,rtol=0,atol=0)
    assert stats['head_transfers']==2
    head.forward=original


def test_cached_embedding_keeps_bytes_and_original_hook_requirement_without_old_grad():
    value=torch.randn(1,13,16,dtype=torch.bfloat16)
    context=dict(inputs=dict(inputs_embeds=value),input_requires_grad=True)
    first=storage.model_inputs(context)['inputs_embeds'];first.sum().backward()
    second=storage.model_inputs(context)['inputs_embeds']
    assert first is not second and second.requires_grad and second.grad is None
    assert value.grad is None and second.data_ptr()==value.data_ptr()
    torch.testing.assert_close(second,value,rtol=0,atol=0)
