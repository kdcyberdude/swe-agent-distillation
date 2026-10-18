import inspect
import json

import pytest

from benchmarks.training_perf import large_sft_trace_lowering as worker


def trace(split_CPU_dispatch=False):
    events=[];label='SFT_Marlin[L=23,M=468,N=20480,K=5376,stem=self_attn.q_proj]'
    for invocation,start in enumerate((1,5)):
        events.append(dict(ph='X',cat='user_annotation',name=label,pid=100,tid=100,ts=start,dur=3,args={}))
        for part in range(2 if split_CPU_dispatch else 1):
            external=1+invocation*(2 if split_CPU_dispatch else 1)+part
            events.append(dict(ph='X',cat='cpu_op',name='_C::marlin_gemm',pid=100,tid=100,ts=start+1+.5*part,
                dur=.3 if split_CPU_dispatch else 1,args={'External id':external}))
    for index,(gpu_start,duration) in enumerate(((10,6),(16,2),(30,4),(34,1))):
        invocation,part=divmod(index,2);external=1+invocation*(2 if split_CPU_dispatch else 1)+(part if split_CPU_dispatch else 0)
        api_start=2+4*invocation+.5*part+.1;correlation=10+index
        events.append(dict(ph='X',cat='cuda_runtime',name='cudaLaunchKernel',pid=100,tid=100,ts=api_start,dur=.1,
            args={'External id':external,'correlation':correlation}))
        events.append(dict(ph='X',cat='kernel',name='void marlin::Marlin<test>()',ts=gpu_start,dur=duration,
            args={'External id':external,'correlation':correlation,'device':3,'stream':7,'grid':[128,1,1],
                'block':[128,1,1],'registers per thread':16,'shared memory':101376}))
    events.append(dict(ph='X',cat='kernel',name='ncclSendRecv',ts=8,dur=20,args={'device':3,'stream':9,'grid':[1,1,1],
        'block':[128,1,1],'registers per thread':16,'shared memory':98560}))
    return dict(deviceProperties=[dict(id=3,name='mock4090',numSms=128,regsPerMultiprocessor=65536,sharedMemPerMultiprocessor=102400)],traceEvents=events)


@pytest.mark.parametrize('split_CPU_dispatch',(False,True))
def test_one_operator_can_lower_to_multiple_calls_and_kernels_without_mixing_positions(split_CPU_dispatch):
    result=worker.analyze(trace(split_CPU_dispatch),3,range(21,29),2)
    assert result['native_annotation_calls']==2 and result['matched_CUDA_Marlin_kernels']==4
    assert result['native_CPU_dispatches']==(4 if split_CPU_dispatch else 2)
    assert result['native_annotations_with_observed_GPU_kernels']==2
    assert result['all_native_CUDA_kernel_launch_APIs_and_GPU_kernels_correlated']
    assert result['native_CUDA_kernel_launch_APIs']==result['native_CUDA_GPU_kernel_launches']==4
    assert [r['native_annotation_CUDA_kernel_ordinal'] for r in result['groups']]==[0,1]
    assert [r['conditional_full_over_no_NCCL'] for r in result['groups']]==[1.5,2]
    assert result['samples'][0]['register_incompatible_NCCL_overlap_fraction']==0
    assert result['samples'][0]['shared_memory_incompatible_NCCL_overlap_fraction']==1
    assert result['samples'][0]['GPU_start_minus_CUDA_launch_API_end_us']==pytest.approx(7.8)
    assert not result['causal_slowdown_proven'] and not result['MFU_qualified']


def test_missing_launch_api_is_not_relabelled_as_successful_kernel_coverage():
    value=trace();value['traceEvents']=[r for r in value['traceEvents'] if not(r.get('cat')=='cuda_runtime' and r['args']['correlation']==11)]
    with pytest.raises(AssertionError,match='coverage differs'):worker.analyze(value,3,range(21,29),2)


def test_different_lowering_counts_cannot_create_conditional_speed_ratios():
    value=trace();value['traceEvents']=[r for r in value['traceEvents'] if not(r.get('args',{}).get('correlation')==13)]
    result=worker.analyze(value,3,range(21,29),2)
    assert len(result['groups'])==3 and all(r['conditional_full_over_no_NCCL'] is None for r in result['groups'])


def test_original_parser_validation_is_unchanged_before_readonly_extension():
    before='    return dict(rank=rank,';after='    _capture_locals(locals())\n'+before
    assert worker.source().replace(after,before,1)==inspect.getsource(worker.parent.analyze)


def test_streamed_native_launch_join_matches_full_record_analysis(tmp_path):
    value=trace(True);path=tmp_path/'trace.json';path.write_text(json.dumps(value))
    filtered,stats=worker.read(path)
    assert stats['retained_native_CUDA_kernel_launch_APIs']==4 and stats['raw_trace_passes']==2
    assert worker.analyze(filtered,3,range(21,29),2)==worker.analyze(value,3,range(21,29),2)
