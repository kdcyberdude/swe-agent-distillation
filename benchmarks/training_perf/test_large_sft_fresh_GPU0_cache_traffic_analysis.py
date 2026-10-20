import pytest
from benchmarks.training_perf.large_sft_fresh_GPU0_cache_traffic_analysis import analyze


def trace():
    events=[]
    for index,(phase,start) in enumerate((phase,start) for phase in ('forward','backward') for start in range(24576,32768,1024)):
        ts=index*1000;correlation=100+index
        events.extend([
            dict(ph='X',cat='user_annotation',name=f'SFT_packet[phase={phase},document=2,start={start}]',ts=ts,dur=200,pid=7,tid=11),
            dict(ph='X',cat='user_annotation',name=f'SFT_read_host[L=20,start={start},fields=gate,up,down]',ts=ts+20,dur=50,pid=7,tid=22),
            dict(ph='X',cat='cuda_runtime',name='cudaMemcpyAsync',ts=ts+40,dur=5,pid=7,tid=22,args={'correlation':correlation}),
            dict(ph='X',cat='gpu_memcpy',name='Memcpy HtoD',ts=ts+150,dur=20,pid=0,tid=9,args={'correlation':correlation,'device':0,'bytes':8000})])
    return {'traceEvents':events}


def test_worker_thread_and_delayed_copy_ownership_preserves_actual_bytes():
    result=analyze(trace());assert result['all16_packet_annotations_verified']
    assert result['all_selected_copy_records']==[dict(name='Memcpy HtoD',calls=16,bytes=128000,summed_seconds=.00032)]
    assert result['read_owners'][0]['copies']==result['all_selected_copy_records']
    assert result['read_owners'][0]['fields']==['gate','up','down'] and not result['causal_cache_gain_proven']


def test_foreign_device_and_missing_packet_are_rejected():
    value=trace();value['traceEvents'][-1]['args']['device']=1
    with pytest.raises(AssertionError,match='foreign GPU'):analyze(value)
    value=trace();value['traceEvents']=value['traceEvents'][4:]
    with pytest.raises(AssertionError):analyze(value)
