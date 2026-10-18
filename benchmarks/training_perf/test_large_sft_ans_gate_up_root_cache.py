import pytest

from benchmarks.training_perf import large_sft_ans_gate_up_root_cache as cache
from benchmarks.training_perf import large_sft_ans_gate_up_stage_probe as worker
from benchmarks.training_perf import large_sft_ans_gate_up_stage_readout as audit


def test_host_layout_keeps_each_raw_down_once_and_original_anchor_positions():
    for index in range(20,29):
        for GPU_MLP in (False,True):
            fields=cache.host_fields(20,index,GPU_MLP)
            assert len(dict(fields))==len(fields) and dict(fields)['down']==5376
            assert ('root' in dict(fields))==(index in (20,23,26))
            assert ('gate' in dict(fields))==(not GPU_MLP)
    assert sum(39*1024*sum(width for _,width in cache.host_fields(20,index,index in (24,25,26,27,28)))*2
        for index in range(20,29))==22757769216


@pytest.mark.parametrize('raises',[False,True])
def test_two_field_backend_and_host_function_restore_with_all_parent_patches(raises):
    base=cache.base
    before=(base.host_fields,cache.parent.records.Backend,base.cache.Cache.put,base.Roots.read_encoded,base.cache.Cache.report)
    def exercise():
        with cache.binding({}) as proof:
            assert base.host_fields is cache.host_fields and cache.parent.records.Backend is cache.records.Backend
            assert base.BOUND and proof['H2D_allocation_stream']=='copy'
            if raises:raise RuntimeError('stage failure')
        return proof
    if raises:
        with pytest.raises(RuntimeError):exercise()
    else:assert exercise()['gate_up_backend_and_host_layout_restored']
    assert before==(base.host_fields,cache.parent.records.Backend,base.cache.Cache.put,base.Roots.read_encoded,base.cache.Cache.report)
    assert not base.BOUND


def test_gate_up_stage_keeps_native_gradient_and_full_root_hash_gates():
    source=worker.source()
    assert 'import large_sft_ans_gate_up_root_cache as anchors' in source
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456" in source
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    source=audit.source()
    assert 'down=total*9*5376*2' in source
    assert "fields=['root','O','down']" in source
