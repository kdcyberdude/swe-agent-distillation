from benchmarks.training_perf import large_sft_global_token_forward as candidate
from benchmarks.training_perf import large_sft_global_token_stream as stream


def test_forward_native_pack_reuse_composes_with_query_range_inverse():
    source=stream.transform(candidate.source());compile(source,'native pack reuse range','exec')
    assert 'high=ph.reshape(batch,groups*length,nkeys)' in source
    assert 'workk[first:last].add_(groupk)' in source
    assert 'return dq, dk[:,:,_start:_end].to(k.dtype)' in source
