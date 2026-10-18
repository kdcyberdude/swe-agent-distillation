import pytest

from benchmarks.training_perf import large_sft_ans_encode_profile_root_cache as cache
from benchmarks.training_perf import large_sft_ans_encode_profile_stage_probe as worker


@pytest.mark.parametrize('raises',[False,True])
def test_profile_backend_restores_all_nested_bindings_on_success_and_failure(raises):
    base=cache.parent.parent.base
    before=(cache.parent.records,cache.parent.parent.records,cache.parent.parent.parent.records.Backend,
        base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    proof={}
    try:
        with cache.binding({}) as proof:
            assert cache.parent.records is cache.records
            assert cache.parent.parent.parent.records.Backend is cache.profile.Backend
            assert base.BOUND and 'down' in dict(base.host_fields(20,24,True))
            if raises:raise RuntimeError('diagnostic stage failure')
    except RuntimeError:
        assert raises
    assert proof['encode_profile_backend_source_restored']
    assert before==(cache.parent.records,cache.parent.parent.records,cache.parent.parent.parent.records.Backend,
        base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    assert not base.BOUND


def test_stage_observer_keeps_quota_native_gradients_and_packet_controls():
    changed=worker.source()
    assert 'import large_sft_ans_encode_profile_root_cache as anchors' in changed
    assert 'worker=_guarded_worker(torch,worker,plan)' in changed
    assert 'with _selection(worker), anchors.binding(plan,debug=False)' in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed and '_profiles(samples)' in changed
