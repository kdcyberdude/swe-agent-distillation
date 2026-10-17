import ast

from benchmarks.training_perf import large_sft_fused_local_vjp as candidate


def test_key_query_tiles_cover_every_contributor_at_window_and_partial_boundaries():
    for length in (1,13,129,1024,1025,32212):
        starts={0, max(0,((length-1)//candidate.N)*candidate.N)}
        if length>1024:starts.add(1024)
        for start in starts:
            rows={r for q in candidate.key_query_blocks(length,start) for r in range(q,q+candidate.M) if r<length}
            for key in range(start,min(start+candidate.N,length)):
                contributors=set(range(key,min(key+1024,length)))
                assert contributors<=rows
            assert len(rows)<=1024+candidate.N+candidate.M


def test_kernel_construction_is_lazy_and_has_no_atomic_or_precision_shortcut():
    ast.parse(candidate.SOURCE)
    assert candidate.kernels.cache_info().currsize==0
    assert 'atomic' not in candidate.SOURCE and 'tf32' not in candidate.SOURCE
    assert candidate.SOURCE.count('sub.rn.f32')==3
    assert candidate.SOURCE.count('rows[:,None]==0')==2
