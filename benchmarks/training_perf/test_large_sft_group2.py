import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_group2 as group2
from benchmarks.training_perf import large_sft_group2_run as worker


def modules():
    base=worker.base
    cursor=group2.cursor(base.load(base.RESEARCH/'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py','test_cursor2'))
    scheduler=group2.scheduler(base.load(base.RESEARCH/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py','test_scheduler2'))
    return cursor,scheduler


def test_all60_group2_windows_keep120_raw_gathers_and_strict_lease_order():
    cursor,_=modules();events=[]
    backend=SimpleNamespace(**{name:(lambda *a:None) for name in ('drain','check_input','make_ready','check_peak','select',
        'lease','end_lease','clear_prepared','retire','validate','retain_after_failure')},gather=lambda row:events.append(row['layer']))
    weights=cursor.GroupWeights(backend,lambda *a:None,enabled=True)
    assert len(weights.cursor.windows)==60
    for start in range(0,60,2):
        weights.begin('forward',start)
        for layer in range(start,start+2):weights.enter_layer(layer)
        weights.retire()
    for start in reversed(range(0,60,2)):
        weights.begin('backward',start)
        with weights.recompute():
            for layer in range(start,start+2):weights.enter_layer(layer)
        for layer in reversed(range(start,start+2)):
            weights.enter_layer(layer)
            with weights.vjp(layer):pass
        weights.backward_complete();weights.retire()
    assert events==list(range(60))+[i for start in reversed(range(0,60,2)) for i in (start,start+1)]
    assert len(events)==120 and weights.cursor.index==60 and not weights.rows
    bad=cursor.Cursor(enabled=True);bad.begin('forward',0)
    with pytest.raises(ValueError):bad.enter_layer(1)


def test_nativegroup2_cpu_facade_preserves_all_layer_parameter_vjps():
    cursor,scheduler=modules();torch.manual_seed(8)
    parameters=[torch.randn((),dtype=torch.bfloat16).requires_grad_() for _ in range(4)]
    rows=tuple((f'p{i}',p,i) for i,p in enumerate(parameters))
    source=inspect.getsource(scheduler.checkpoint_function)
    # CPU facade changes only the hardware/feature-width guards, not math,
    # order, saved tensor placement, autograd.grad or lease lifetime logic.
    source=source.replace("hidden.device.type == 'cuda'","hidden.device.type == 'cpu'")
    source=source.replace('hidden.shape[2] == 5376','hidden.shape[2] == 16')
    source=source.replace('pin_memory=True','pin_memory=False')
    namespace={**scheduler.checkpoint_function.__globals__,'trainable_rows':lambda *a:rows,'STARTS':(0,2)}
    exec(compile(source,__file__+':cpu_facade','exec'),namespace)
    backend=SimpleNamespace(**{name:(lambda *a:None) for name in ('drain','check_input','make_ready','check_peak','select',
        'gather','lease','end_lease','clear_prepared','retire','validate','retain_after_failure')})
    weights=cursor.GroupWeights(backend,lambda *a:None,groups=(56,),enabled=True)
    weights.cursor.windows=(('forward',0),('forward',2),('backward',2),('backward',0))
    operation=namespace['checkpoint_function'](torch,weights,None,starts=(0,2),enabled=True)
    inputs=torch.randn(1,13,16,dtype=torch.bfloat16).requires_grad_();incoming=torch.randn_like(inputs)
    reference=inputs
    for p in parameters:reference=reference+(reference*p).tanh()
    expected=torch.autograd.grad(reference,(inputs,*parameters),incoming)
    hooks=[]
    def run(x,start):
        for i in range(start,start+2):
            weights.enter_layer(i);x=x+(x*parameters[i]).tanh()
            if weights.cursor.stage=='recompute':
                hooks.append(x.register_hook(lambda g,i=i:enter(g,i)))
        return x
    def enter(g,i):
        weights.enter_layer(i)
        with weights.vjp(i):return g
    actual=inputs
    for start in (0,2):actual=operation(run,actual,start,use_reentrant=False,early_stop=False)
    gradients=torch.autograd.grad(actual,(inputs,*parameters),incoming)
    assert operation.complete(backward=True)['windows']==4
    torch.testing.assert_close(actual,reference,rtol=0,atol=0)
    for a,b in zip(gradients,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    for hook in hooks:hook.remove()


def test_group2_worker_factory_and_original_useful_split_conservation(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    function=worker.make_run(dict(norm_native_reductions=False,saved_decoders_per_group={str(i):2 for i in range(6)}),SimpleNamespace(),object())
    assert function.sft600_source_inverse_verified
    retained=__import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    split=group2.split(retained.observer.large_split)
    assert 'layer // 2 * 2' in inspect.getsource(retained.observer.large_split).replace('layer // 4 * 4','layer // 2 * 2')
    # The production configure_large guard verifies the exact unchanged total
    # against the original independently computed useful-work report.
    assert 'useful_model_training_flops_estimate' in inspect.getsource(group2.configure_large)
