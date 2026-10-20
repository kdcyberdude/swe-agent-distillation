from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU2_marlin_trace as analysis


def fixture():
    program=[dict(kind='compute',task=['F',2,0,0]),dict(kind='compute',task=['B',2,0,0])]
    kernels=[dict(ts=index*10,dur=2,args=dict(stream=7,correlation=index)) for index in range(5)]
    window=dict(name='SFT_packet[phase=backward,document=2,start=0]',ts=100,dur=20,pid=1,tid=2)
    runtime=[dict(ts=105,dur=3,pid=1,tid=3,args=dict(correlation=4))]
    return kernels,program,[0],[window],runtime


def test_exact_native_order_is_checked_by_autograd_thread_dispatch():
    assigned,witnesses=analysis.assign(*fixture())
    assert [identity['projection'] for _,identity in assigned]==['QKV','O','gate_up','down','QKV']
    assert [identity['phase'] for _,identity in assigned]==['F']*4+['B']
    assert witnesses==[dict(document=2,start=0,all_backward_layer_QKV_dispatches_matched=1)]


def test_wrong_counts_streams_and_dispatch_ownership_reject_order_attribution():
    for change in ('missing','stream','correlation','phase','no_witness'):
        kernels,program,indices,windows,runtime=deepcopy(fixture())
        if change=='missing':kernels.pop()
        if change=='stream':kernels[0]['args']['stream']=8
        if change=='correlation':runtime[0]['args']['correlation']=0
        if change=='phase':program[0]['task'][0]='X'
        if change=='no_witness':windows=[]
        with pytest.raises(AssertionError):analysis.assign(kernels,program,indices,windows,runtime)
