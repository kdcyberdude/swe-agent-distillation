from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU2_marlin_trace as analysis


def fixture():
    program=[dict(kind='compute',task=['F',2,0,0]),dict(kind='compute',task=['B',2,0,0])]
    kernels=[dict(name='marlin::Marlin<1,2,3,4,256,4,16,4>',ts=index*10,dur=2,args=dict(stream=7,correlation=index)) for index in range(5)]
    window=dict(name='SFT_packet[phase=backward,document=2,start=0]',ts=100,dur=20,pid=1,tid=2)
    runtime=[dict(ts=105,dur=3,pid=1,tid=3,args=dict(correlation=4))]
    return kernels,program,[0],[window],runtime,[1024,1024,1024]


def test_exact_native_order_is_checked_by_autograd_thread_dispatch():
    assigned,witnesses=analysis.assign(*fixture())
    assert [identity['projection'] for _,identity in assigned]==['QKV','O','gate_up','down','QKV_current']
    assert [identity['phase'] for _,identity in assigned]==['F']*4+['B']
    assert witnesses==[dict(document=2,start=0,all_backward_layer_QKV_logical_calls_matched=1,all_bulk_and_tail_kernels_matched=1)]


def test_wrong_counts_streams_and_dispatch_ownership_reject_order_attribution():
    for change in ('missing','stream','correlation','phase','no_witness','variant'):
        kernels,program,indices,windows,runtime,lengths=deepcopy(fixture())
        if change=='missing':kernels.pop()
        if change=='stream':kernels[0]['args']['stream']=8
        if change=='correlation':runtime[0]['args']['correlation']=0
        if change=='phase':program[0]['task'][0]='X'
        if change=='no_witness':windows=[]
        if change=='variant':kernels[0]['name']='marlin::Marlin<1,2,3,4,256,2,16,4>'
        with pytest.raises(AssertionError):analysis.assign(kernels,program,indices,windows,runtime,lengths)


def test_natural_tail_includes_the_cleanup_kernel_in_the_same_logical_projection():
    kernels,program,indices,windows,runtime,lengths=fixture();lengths[2]=334
    kernels=[dict(name=f'marlin::Marlin<1,2,3,4,256,{4 if i%2==0 else 1},16,4>',ts=i*10,dur=2,args=dict(stream=7,correlation=i)) for i in range(10)]
    runtime=[dict(ts=105+i,dur=1,pid=1,tid=3,args=dict(correlation=i)) for i in (8,9)]
    assigned,witnesses=analysis.assign(kernels,program,indices,windows,runtime,lengths)
    assert len(assigned)==10 and len({identity['operation'] for _,identity in assigned})==5
    assert witnesses[0]['all_backward_layer_QKV_logical_calls_matched']==1 and witnesses[0]['all_bulk_and_tail_kernels_matched']==2


def test_local_lookahead_moves_previous_full_block_before_fresh_current_tail():
    lengths=[1024,1024,1358]
    first=list(analysis.native_calls('B',2,1,[0,5],lengths));last=list(analysis.native_calls('B',2,0,[0,5],lengths))
    assert [(row['layer'],row['projection'],row['source_chunk'],row['rows']) for row in first]==[
        (5,'QKV_current',1,334),(0,'QKV_lookahead',0,1024),(0,'QKV_current',1,334)]
    assert [(row['layer'],row['projection'],row['source_chunk'],row['rows']) for row in last]==[(5,'QKV_current',0,1024)]
