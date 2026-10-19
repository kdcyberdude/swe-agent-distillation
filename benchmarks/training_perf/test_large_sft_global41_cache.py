from types import FunctionType

import pytest

from benchmarks.training_perf import large_sft_global41_cache as model
from benchmarks.training_perf import test_large_sft_global47_cache as controls


def test_fixed_second_global_swap_conserves_all_host_bytes():
    from benchmarks.training_perf.large_sft_fresh_global47_model import GPU_MLP
    after=model.swap(GPU_MLP)
    assert len(after)==len(GPU_MLP)==31 and set(after)^set(GPU_MLP)=={41,42}
    width=lambda indices:sum(sum(w for _,w in model.roots.host_fields(41,i,i in indices)) for i in range(41,48))
    assert width(after)==width(GPU_MLP)
    for bad in (after,(*GPU_MLP,42),tuple(i for i in GPU_MLP if i!=47)):
        with pytest.raises(AssertionError):model.swap(bad)


def test_actual_global41_constructor_and_binding_restore_after_failure():
    check=controls.test_global_constructor_forwards_cache_flag_pool_document_and_original_provider
    check=FunctionType(check.__code__,{**check.__globals__,'m':model},check.__name__)
    check(41,True);check(47,True)
    before=model.mixed.Stage.__init__,model.static._initialize
    with pytest.raises(RuntimeError,match='new site failed'):
        with model.binding(debug=False) as proof:
            assert proof['global_MLP_cache_allowlist']==[41,47] and model.roots.BOUND
            raise RuntimeError('new site failed')
    assert (model.mixed.Stage.__init__,model.static._initialize)==before
    assert not model.roots.BOUND and proof['restored'] and proof['global47_source_binding_restored']


def test_only_fixed_global_sites_change_and_other_globals_stay_rejected():
    assert model.global_source().replace('index in (41,47)','index==47')==model.parent.global_source()
    assert model.stage_source().replace('index in (41,47)','index==47')==model.parent.stage_source()
    namespace=dict(model.static._initialize.__globals__)
    exec(compile(model.global_source(),'<fixed_two_globals>','exec'),namespace)
    for index in (5,11,17,23,29,35,53,59):
        with pytest.raises(AssertionError):namespace['__init__'](object(),object(),object(),index,pools={},document=0,GPU_MLP=True)
