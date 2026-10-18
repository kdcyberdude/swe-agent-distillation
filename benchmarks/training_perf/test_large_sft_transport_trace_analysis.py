import pytest

from benchmarks.training_perf import large_sft_transport_trace_analysis as worker


def trace():
    def cpu(name,first,duration,external):
        return dict(ph='X',cat='cpu_op',name=name,pid=100,tid=100,ts=first,dur=duration,args={'External id':external})
    def kernel(name,first,duration,external,stream,block,regs):
        return dict(ph='X',cat='kernel',name=name,ts=first,dur=duration,args={'External id':external,
            'device':3,'stream':stream,'grid':[128,1,1],'block':[block,1,1],'registers per thread':regs,'shared memory':0})
    label='SFT_Marlin[L=23,M=1024,N=16384,K=5376,stem=self_attn.q_proj]'
    events=[cpu(label,1,3,101),cpu('_C::marlin_gemm',2,1,1),cpu(label,5,3,102),cpu('_C::marlin_gemm',6,1,2),
        kernel('void marlin::Marlin<test>()',10,10,1,7,256,255),kernel('void marlin::Marlin<test>()',30,5,2,7,256,255),
        kernel('ncclDevKernel_SendRecv',8,20,10,9,512,20)]
    events[0]['cat']=events[2]['cat']='user_annotation'
    events.extend(dict(ph='X',cat='gpu_memcpy',name='Memcpy',ts=first,dur=last-first,args={'device':3,'stream':10})
        for first,last in ((9,12),(11,13),(17,21)))
    return dict(deviceProperties=[dict(id=3,name='mock4090',numSms=128,regsPerMultiprocessor=65536)],traceEvents=events)


def test_shape_correlated_overlap_is_not_a_causal_slowdown_claim():
    result=worker.analyze(trace(),3,range(21,29),2)
    assert result['all_Marlin_shapes_correlated'] and result['matched_CUDA_Marlin_kernels']==2
    assert result['samples'][0]['NCCL_overlap_fraction']==1
    assert result['samples'][0]['memcpy_overlap_fraction']==pytest.approx(.6)
    assert result['samples'][0]['register_incompatible_NCCL_overlap_fraction']==1
    assert result['samples'][0]['CPU_dispatch_duration_us']==1
    assert result['samples'][0]['native_annotation_duration_us']==3
    assert result['samples'][0]['GPU_start_minus_CPU_dispatch_end_us']==7
    group=result['groups'][0]
    assert group['conditional_full_over_no_NCCL']==2 and group['stratum_counts']==dict(no_NCCL=1,full_NCCL=1,partial_NCCL=0)
    assert group['nominal_waves_full_device']==1 and group['hypothetical_waves_one_SM_unavailable']==2
    assert not result['causal_slowdown_proven'] and not result['MFU_qualified']
    assert result['all_native_CPU_dispatches_have_correlated_Marlin'] and result['native_annotations_without_CPU_dispatch']==0


def test_overlapping_copy_or_network_records_are_unioned_once():
    rows=worker.Intervals([(1,4),(2,5),(5,6),(10,12)])
    assert rows.fraction(0,15)==pytest.approx(7/15)
    assert rows.fraction(3,11)==pytest.approx(4/8)


@pytest.mark.parametrize('mutation',('external','annotation','mixed_shape'))
def test_missing_correlation_or_mixed_shape_cannot_create_strong_strata(mutation):
    value=trace()
    if mutation=='external':value['traceEvents'][4]['args']['External id']=999
    elif mutation=='annotation':value['traceEvents'][0]['name']='untagged'
    else:value['traceEvents'][2]['name']=value['traceEvents'][2]['name'].replace('N=16384','N=32768')
    result=worker.analyze(value,3,range(21,29))
    if mutation=='mixed_shape':
        assert len(result['groups'])==2 and all(g['conditional_full_over_no_NCCL'] is None for g in result['groups'])
    else:assert not result['all_Marlin_shapes_correlated'] and len(result['unmatched_CUDA_Marlin_kernels'])==1


def test_foreign_device_and_annotation_receipt_are_rejected():
    value=trace();value['traceEvents'][4]['args']['device']=1
    with pytest.raises(AssertionError,match='Foreign device'):worker.analyze(value,3,range(21,29))
    with pytest.raises(AssertionError,match='receipt'):worker.analyze(trace(),3,range(21,29),3)


def test_same_stream_work_is_not_reported_as_compute_overlap():
    value=trace();value['traceEvents'][6]['args']['stream']=7
    result=worker.analyze(value,3,range(21,29))
    assert all(s['NCCL_overlap_fraction']==0 for s in result['samples'])


def test_register_lower_bound_does_not_invent_architecture_rounding():
    value=trace();value['traceEvents'][6]['args'].update(block=[1,1,1],**{'registers per thread':16})
    result=worker.analyze(value,3,range(21,29))
    assert result['samples'][0]['NCCL_overlap_fraction']==1
    assert result['samples'][0]['register_incompatible_NCCL_overlap_fraction']==0


def test_activity_budget_exposes_other_kernels_without_counting_overlaps_twice():
    result=worker.analyze(trace(),3,range(21,29))
    budget=result['activity_budget']
    assert budget['activity_envelope_seconds']==pytest.approx(27e-6)
    assert budget['kernel_union_seconds']==pytest.approx(25e-6)
    assert budget['kernel_and_memcpy_union_seconds']==pytest.approx(25e-6)
    assert budget['summed_kernel_seconds_overlaps_are_not_additive']==pytest.approx(35e-6)
    assert budget['top_non_NCCL_launch_strata'][0]['calls']==2


def test_gpu_mirror_annotations_do_not_double_cpu_shape_receipt():
    value=trace()
    mirrors=[{**value['traceEvents'][i],'cat':'gpu_user_annotation','pid':3,'tid':7} for i in (0,2)]
    value['traceEvents'].extend(mirrors)
    result=worker.analyze(value,3,range(21,29),2)
    assert result['native_annotation_calls']==result['matched_CUDA_Marlin_kernels']==2
    assert result['native_annotations_without_CPU_dispatch']==0


def test_label_like_cpu_operators_are_not_user_annotations():
    value=trace();value['traceEvents'].append({**value['traceEvents'][0],'cat':'cpu_op'})
    result=worker.analyze(value,3,range(21,29),2)
    assert result['native_annotation_calls']==2 and result['all_Marlin_shapes_correlated']
