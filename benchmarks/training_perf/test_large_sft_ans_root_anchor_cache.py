from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_ans_root_anchor_cache as cache
from benchmarks.training_perf import large_sft_ans_root_anchor_stage_probe as worker


@pytest.mark.parametrize('raises',[False,True])
def test_ANS_binding_restores_all_shared_sources_on_success_and_failure(raises):
    base=cache.base
    before=(base.cache.Cache.put,base.cache.Cache.report,base.Roots.read_encoded,base.mixed.Stage.finish)
    native=base.cache.parent.codec
    def exercise():
        with cache.binding({}) as proof:
            assert base.cache.Cache.put is not before[0]
            assert base.cache.parent.codec is native and base.BOUND
            assert proof['H2D_allocation_stream']=='copy'
            if raises:raise RuntimeError('stage failed')
        return proof
    if raises:
        with pytest.raises(RuntimeError,match='stage failed'):exercise()
    else:
        assert exercise()['ANS_source_binding_restored']
    assert before==(base.cache.Cache.put,base.cache.Cache.report,base.Roots.read_encoded,base.mixed.Stage.finish)
    assert not base.BOUND and base.cache.parent.codec is native


def test_ANS_stage_keeps_original_debug_and_gradient_checks():
    changed=worker.source()
    assert 'with anchors.binding(plan,debug=True)' in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed
    assert "len(checks)==expected" in changed and '_validate_backend(binding)' in changed


def test_partial_field_read_preserves_generation_checks_and_prior_borrow():
    calls=[]
    class Value:
        def numel(self):return 397*21504
        def view(self,*shape):assert shape==(1,397,21504);return self
    packed=SimpleNamespace(record_stream=lambda stream:calls.append(('stream',stream)))
    metadata=dict(tokens=397)
    state=SimpleNamespace(root_index=27,encoded={0:(packed,metadata)},root_decode_launches=1,
        check=lambda start:calls.append(('check',start)))
    down=object()
    roots=SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda device:'compute')),
        device=0,data={(27,0,'down'):down},stream_check=lambda:calls.append('stream_check'),
        size=lambda start,state:397,row=lambda value:value,observe=lambda:calls.append('observe'))
    def decode(torch,value,description,names):
        assert value is packed and description is metadata and names==['gate','up']
        assert calls[:3]==['stream_check',('check',0),('stream','compute')]
        return dict(gate=Value(),up=Value())
    cache.read_encoded(SimpleNamespace(decode=decode),roots,state,0,['gate','up'])
    assert roots.data[27,0,'down'] is down and set(roots.data)=={(27,0,name) for name in ('gate','up','down')}
    assert state.root_decode_launches==3 and calls[-1]=='observe'
