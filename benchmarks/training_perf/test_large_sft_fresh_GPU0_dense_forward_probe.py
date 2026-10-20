from benchmarks.training_perf import large_sft_fresh_GPU0_dense_forward_probe as worker
from benchmarks.training_perf.test_large_sft_fresh_GPU0_Marlin_forward_probe import cases


def test_cached_only_gain_cannot_admit_decoding_or_a_stage_weight_cache():
    rows=cases()
    for row in rows:row['timing']['1']=dict(seconds=[.004]*5,median_seconds=.004)
    result=worker.summarize(rows)
    assert not result['passed'] and result['modes'][1]['speedup']>1.05
    assert not result['modes'][1]['shortlisted'] and not result['modes'][1]['whole_stage_BF16_cache_memory_admitted']
    assert not result['model_integration_admitted'] and result['decode_cost_included_in_mode1']


def test_worker_keeps_gates_and_times_a_fresh_decode_per_candidate_call():
    assert worker.run.__globals__['validate'] is worker.validate
    assert worker.run.__globals__['summarize'] is worker.summarize
    source=worker.source()
    assert "operations['1']=lambda:torch.mm(values,decoder.decode(packed,scales,indices,n=n,k=k,group_n=n,offset=0).T,out=target)" in source
    assert "'V4 whole grouped BF16 weights differ'" in source
    assert "metrics.metric(torch,operation(),reference)" in source and "timing=timings(torch,operations)" in source
