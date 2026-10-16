"""Projection witnesses wait for both graph inputs and preserve the frozen ledger."""
from pathlib import Path
import pytest
import torch
from benchmarks.training_perf.test_small_sft_layer_observer import load


def test_two_input_shared_slice_graph_is_unchanged_and_both_gradients_close_each_record():
    module=load('small_sft_util50_projection_observer.py');observer=object.__new__(module.Observer)
    observer.torch=torch;observer.capture_disabled=False;observer.phase=lambda:'backward'
    observer.tensor_handles=[];observer.projection_completed=[];events=[];records=[]
    def begin(unit,phase,value):
        ticket=dict(row=dict(unit=unit,useful_flops=value));records.append(ticket['row']);events.append(('begin',unit));return ticket
    observer.begin=begin;observer.end=lambda ticket:events.append(('end',ticket['row']['unit']))
    torch.manual_seed(53);x=torch.randn(1,7,4,dtype=torch.float64,requires_grad=True)
    side=torch.randn(1,7,2,4,dtype=x.dtype,requires_grad=True);a,b=side[:,:,0,:],side[:,:,1,:]
    w=torch.randn(4,4,dtype=x.dtype);v=torch.randn_like(w)
    y=(x@w+a@v).tanh()+x;z=(y@w+b@v).tanh()+y;incoming=torch.randn_like(z)
    expected=torch.autograd.grad(z,(x,side),incoming,retain_graph=True)
    observer.projection_hooks(0,(x,a),y,500);observer.projection_hooks(1,(y,b),z,600)
    actual=torch.autograd.grad(z,(x,side),incoming)
    assert all(torch.equal(a,b)for a,b in zip(actual,expected))
    assert sorted(observer.projection_completed)==[0,1]and len(events)==4
    assert all(r['projection_input_gradients']==2 and r['projection_hidden_and_per_layer_input_completed']for r in records)
    for handle in observer.tensor_handles:handle.remove()


def test_projection_credit_is_removed_from_global_residual_without_new_work():
    module=load('small_sft_util50_projection_observer.py');o=object.__new__(module.Observer)
    o.attention_calls=[dict(layer_index=i,useful_flops=50,excluded_checkpoint_K_VJP_flops=0)for i in range(35)]
    o.attention_expected=1750;o.attention_started=set(range(35));o.attention_ready=None
    o.mlp_work={i:40 for i in range(35)};o.mlp_completed=list(range(35));o.small_work=5000
    o.groups={name:[dict(count=1,completed=1,expected=1)for _ in range(35)]for name in ('mlp','attention')}
    o.small_linear=[123,3250];o.forward_credit=123;o.update=1;o.summaries=[]
    o.projection_work={i:50 for i in range(35)};o.projection_completed=list(range(35))
    ticket=dict(row=dict(useful_flops=None));o.finish_backward(ticket)
    assert ticket['row']['useful_flops']==100
    assert 1750+1400+sum(o.projection_work.values())+100==o.small_work
    assert o.summaries[-1]['records_expected']==142


@pytest.mark.parametrize('screen',[None,2])
def test_projection_controller_keeps_native_loop_source_inverse(screen):
    controller=load('small_sft_util50_projection_controller.py');native=load('baseline32k-native-sft-loop-v1.py')
    assert callable(controller.base.bind_main(native.main,Path('/tmp/projection-controller'),0,
      ['GPU-'+str(i)for i in range(6)],snapshot_update17=screen is None,fine_observer=True,screen_updates=screen))
