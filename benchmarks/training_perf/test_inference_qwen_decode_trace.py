import gzip
import json

import pytest

from inference_qwen_decode_trace import analyze


def test_mtp_decode_intervals_exclude_prefill_and_union_overlapping_events(tmp_path):
    events=[]
    def event(name,cat,ts,dur):events.append(dict(name=name,cat=cat,ts=ts,dur=dur,ph='X'))
    for start in (100,200):
        event('execute_context_1(1632)_generation_0(0)','gpu_user_annotation',start,10)
        for offset in (20,30):event('execute_context_0(0)_generation_1(5)','gpu_user_annotation',start+offset,5)
    event('nccl_wait','kernel',120,15)
    event('w8a8_block_mm','kernel',122,5)
    event('fused_gdn_decode','kernel',126,3)
    event('dense_gemm','kernel',220,15)
    event('prefill_gemm','kernel',100,10)
    path=tmp_path/'trace.json.gz'
    def write():
        with gzip.open(path,'wt') as stream:json.dump(dict(traceEvents=events,distributedInfo=dict(rank=0),deviceProperties=[dict(name='synthetic')]),stream)
    write();result=analyze(path)
    assert result['decode_annotation_count']==4 and result['decode_seconds']==pytest.approx(30e-6)
    assert result['GPU_event_union_seconds']==pytest.approx(30e-6)
    assert result['non_NCCL_GPU_event_union_seconds']==pytest.approx(22e-6)
    assert result['NCCL_only_active_seconds']==pytest.approx(8e-6)
    assert result['category_union_seconds']['FP8_projection']==pytest.approx(5e-6)
    assert result['category_union_seconds']['dense_GEMM_GEMV']==pytest.approx(15e-6)
    assert 'prefill_gemm' not in [r['name'] for r in result['top_operations']]
    for event in events:event['name']=event['name'].replace('generation_1(5)','generation_1(1)')
    write()
    with pytest.raises(ValueError,match='two actual decode intervals'):analyze(path)
