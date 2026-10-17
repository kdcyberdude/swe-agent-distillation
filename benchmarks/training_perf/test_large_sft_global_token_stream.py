import pytest

from benchmarks.training_perf import large_sft_global_token_stream as candidate
from benchmarks.training_perf import large_sft_native_backward_kv_attention as native
from benchmarks.training_perf import large_sft_score_delta_attention as current


def test_query_range_inverse_applies_to_native_and_current_PDS_sources():
    for original in (native.source(),current.source()):
        changed=candidate.transform(original)
        compile(changed,'global token stream','exec')
        assert 'workk[first:last].add_(groupk)' in changed
        assert 'workv[first:last].add_(groupv)' in changed
        assert 'batches = reversed(list(batches))' in changed
        assert 'gk = k[0, first:last, key_start:end]' in changed


def test_natural_tail_forward_and_reverse_visitation_is_complete():
    total=32212;parts=[(s,min(total,s+1024)) for s in range(0,total,1024)]
    for backward in (False,True):
        cursor=candidate.Cursor(total,backward)
        for start,end in reversed(parts) if backward else parts:
            cursor.begin(start,end);cursor.complete()
        cursor.finish();assert cursor.calls==32


def test_gap_wrong_tile_and_failed_frame_cannot_advance_or_finish():
    cursor=candidate.Cursor(32212)
    for start,end in ((1024,2048),(0,777)):
        with pytest.raises(AssertionError):cursor.begin(start,end)
    with pytest.raises(AssertionError):cursor.finish()
    cursor.begin(0,1024);cursor.failed=True
    with pytest.raises(AssertionError):cursor.complete()
    with pytest.raises(AssertionError):cursor.begin(0,1024)
