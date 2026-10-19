import pytest

from benchmarks.training_perf import large_sft_local_token_stream as candidate


def test_kernel_and_forward_source_inverse_preserves_native_bodies():
    for source in (candidate.forward_source(),candidate.backward_source()):compile(source,'local stream','exec')
    source=candidate.backward_source()
    assert 'start=last-M-(step-first)' in source
    assert 'for sibling in range(2):' in source
    assert 'head*T+rows' in source
    assert 'khi=tl.dot(tl.trans(dh),q,khi' in source


@pytest.mark.parametrize('total',[32078,32101,32140,32142,32157,32212])
def test_reverse_ring_keeps_every_required_future_query_with_natural_tail(total):
    ring=candidate.Ring(total)
    for start in reversed(range(0,total,1024)):
        end=min(total,start+1024)
        assert ring.publish(start,end)==start%2048
        ring.cursor.complete()
    ring.cursor.finish()
    assert ring.cursor.calls==32


def test_ring_rejects_skipped_or_incomplete_future_inputs():
    ring=candidate.Ring(32212)
    with pytest.raises(AssertionError):ring.publish(30720,31744)
    ring.publish(31744,32212);ring.cursor.complete()
    ring.tags[31744%2048]=None
    with pytest.raises(AssertionError,match='overwritten'):ring.publish(30720,31744)
