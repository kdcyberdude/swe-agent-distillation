from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU2_kernel_trace_analysis as analysis


def fixture():
    def event(name,category,start,duration,**args):return dict(ph='X',name=name,cat=category,ts=start,dur=duration,pid=10,tid=11,args=args)
    events=[event('one','kernel',0,100,device=2,grid=[1,1,1],block=[32,1,1],correlation=1),
        event('two','kernel',50,100,device=2,grid=[1,1,1],block=[32,1,1],correlation=2),
        event('Memcpy DtoH','gpu_memcpy',125,75,device=2),event('Memset','gpu_memset',250,25,device=2)]
    for index,start in enumerate(range(24*1024,32*1024,1024)):
        events.append(event(f'SFT_packet[phase=backward,document=2,start={start}]','user_annotation',index*20,10))
    events.append(event('cudaLaunchKernel','cuda_runtime',1,3,correlation=1))
    engine=event('cudaLaunchKernel','cuda_runtime',21,2,correlation=2);engine['tid']=12;events.append(engine)
    annotation=event('SFT_frozen_VJP[L=0,kind=up_proj,M=1024,N=21504,K=5376]','user_annotation',20,9);annotation['tid']=12;events.append(annotation)
    events.append(event('cudaStreamSynchronize','cuda_runtime',211,20,correlation=9))
    return dict(traceEvents=events)


def test_union_deduplicates_overlap_and_excludes_memset_gap_from_kernel_budget():
    report=analysis.analyze(fixture());budget=report['activity_budget']
    assert budget['kernel_union_seconds']==pytest.approx(150e-6)
    assert budget['kernel_and_memcpy_union_seconds']==pytest.approx(200e-6)
    assert budget['summed_kernel_seconds_overlaps_are_not_additive']==pytest.approx(200e-6)
    assert report['all_device_activity_union_seconds']==pytest.approx(225e-6)
    assert report['no_traced_device_activity_within_envelope_seconds']==pytest.approx(50e-6)
    assert len(report['CPU_packet_windows'])==8 and report['eight_packet_correlated_kernel_records']==2
    assert report['CPU_runtime_threads_in_packet_windows']==[11,12]
    assert any(row['name'].startswith('SFT_frozen_VJP[') for row in report['eight_packet_nested_annotations'])
    assert report['eight_packet_CPU_runtime_calls'][0]['name']=='cudaLaunchKernel'
    assert not report['causal_slowdown_proven'] and not report['MFU_qualified'] and not report['speed_promoted']


def test_foreign_devices_and_missing_or_overlapping_packet_windows_fail():
    for change in ('device','missing','overlap'):
        trace=deepcopy(fixture())
        if change=='device':trace['traceEvents'][0]['args']['device']=6
        if change=='missing':trace['traceEvents'].pop(4)
        if change=='overlap':trace['traceEvents'][4]['dur']=30
        with pytest.raises(AssertionError):analysis.analyze(trace)
