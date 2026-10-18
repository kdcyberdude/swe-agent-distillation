import pytest

from benchmarks.training_perf import large_sft_ans_gate_up_direct_root_cache as cache
from benchmarks.training_perf import large_sft_ans_gate_up_direct_stage_probe as worker


@pytest.mark.parametrize('raises',[False,True])
def test_direct_backend_restores_all_nested_sources_even_on_stage_failure(raises):
    base=cache.parent.base
    before=(cache.parent.records,cache.parent.parent.records.Backend,base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    def exercise():
        with cache.binding({}) as proof:
            assert cache.parent.records is cache.records
            assert cache.parent.parent.records.Backend is cache.records.Backend
            assert base.BOUND and 'down' in dict(base.host_fields(20,24,True))
            if raises:raise RuntimeError('direct stage failed')
        return proof
    if raises:
        with pytest.raises(RuntimeError):exercise()
    else:assert exercise()['direct_gate_up_backend_source_restored']
    assert before==(cache.parent.records,cache.parent.parent.records.Backend,base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    assert not base.BOUND


def test_direct_stage_retains_original_root_and_native_gradient_checks():
    changed=worker.source()
    assert 'import large_sft_ans_gate_up_direct_root_cache as anchors' in changed
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456" in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed
