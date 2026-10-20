import pytest
from benchmarks.training_perf.large_sft_fresh_GPU0_packet_trace_analysis import analyze


def fixture():
    rows=[]
    for index,(phase,start) in enumerate((phase,start) for phase in ('forward','backward') for start in range(24576,32768,1024)):
        ts=index*1000;correlation=2*index+1
        rows.append(dict(ph='X',cat='user_annotation',name=f'SFT_packet[phase={phase},document=2,start={start}]',ts=ts,dur=200,pid=7,tid=11))
        rows.append(dict(ph='X',cat='cuda_runtime',name='cudaLaunchKernel',ts=ts+45,dur=5,pid=7,tid=22,args={'correlation':correlation}))
        rows.append(dict(ph='X',cat='kernel',name='native_GEMM',ts=ts+150,dur=20,pid=0,tid=1,args={'device':0,'correlation':correlation}))
        if phase=='backward':
            m=468 if start==31744 else 1024
            rows.append(dict(ph='X',cat='user_annotation',name=f'SFT_frozen_VJP[L=9,kind=gate_proj,M={m},N=21504,K=5376]',ts=ts+20,dur=60,pid=7,tid=22))
            rows.append(dict(ph='X',cat='user_annotation',name='SFT_weight_decode[L=9,kind=gate_proj]',ts=ts+85,dur=35,pid=7,tid=22))
            rows.append(dict(ph='X',cat='cuda_driver',name='cuLaunchKernel',ts=ts+90,dur=5,pid=7,tid=22,args={'correlation':correlation+1}))
            rows.append(dict(ph='X',cat='kernel',name='decode',ts=ts+175,dur=5,pid=0,tid=1,args={'device':0,'correlation':correlation+1}))
    return {'traceEvents':rows}


def test_engine_thread_launches_attribute_delayed_kernels_and_keep_tail_geometry():
    result=analyze(fixture())
    assert result['all16_packet_annotations_and_correlated_CUDA_kernels_verified']
    assert len(result['packet_samples'])==16 and all(row['runtime_threads']==[22] for row in result['packet_samples'])
    vjp=[row for row in result['owner_records'] if row['operation']=='VJP']
    assert {(row['rows'],row['calls']) for row in vjp}=={(1024,7),(468,1)}
    assert all(row['kernel_names']==['native_GEMM'] for row in vjp)
    for row in vjp:assert row['sampled_effective_GEMM_TFLOPs_per_second']==pytest.approx(2*row['rows']*21504*5376/20e-6/1e12)
    assert not result['whole_update_activity_budget_claimed'] and not result['MFU_qualified']


def test_missing_correlations_and_foreign_device_activity_are_not_accepted():
    trace=fixture();next(row for row in trace['traceEvents'] if row['cat']=='kernel')['args']['device']=1
    with pytest.raises(AssertionError,match='foreign GPU'):analyze(trace)
    trace=fixture();next(row for row in trace['traceEvents'] if row['cat']=='kernel')['args']['correlation']=-1
    with pytest.raises(AssertionError,match='no launch-correlated'):analyze(trace)
