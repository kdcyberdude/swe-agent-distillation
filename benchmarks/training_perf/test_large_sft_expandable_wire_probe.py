import inspect

from benchmarks.training_perf import large_sft_expandable_wire_probe as m


def test_allocator_variant_retains_every_packet_and_lifetime_gate():
    assert m.source().replace(m.AFTER,m.BEFORE,1)==inspect.getsource(m.parent.run)
    assert m.run.__globals__['transport'] is m.parent.transport
    assert m.run.__globals__['validate_plan'] is m.parent.validate_plan
    assert m.run.__globals__['_canary'] is m.canary
    assert m.canary.CONFIG=='pinned_max_round_threshold_mb:256,expandable_segments:True'
    assert 'all_actual_buffers_expandable=True' in m.source()
