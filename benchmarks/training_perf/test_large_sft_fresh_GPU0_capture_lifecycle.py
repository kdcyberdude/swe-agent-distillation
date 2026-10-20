from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU0_packet_profile as model
from benchmarks.training_perf.test_large_sft_marlin_resident_cache import RawOwner,Tensor


def test_real_cache_constructor_and_original_profile_hook_own_the_capture_lifecycle(monkeypatch):
    owner=RawOwner();decoder=model.parent.NativeCache.__init__.__globals__['decoder']
    monkeypatch.setattr(decoder,'tables',lambda torch,device:(Tensor((1024,),4,device),Tensor((64,),4,device)))
    cache=model.Cache(owner,[0],6912,0)
    assert cache.capture_open and not cache.GPU0_captured
    cache.GPU0_captured={stem:{'descriptor':{'stem':stem}} for stem in model.STEMS}
    events=[]
    monkeypatch.setitem(model.parent.worker.__globals__,'_record_stage_profile',lambda scope:events.append(('native',scope['repetition'])))
    monkeypatch.setattr(model,'start',lambda scope:events.append('start'))
    monkeypatch.setattr(model,'stop',lambda scope:events.append('stop'))
    scope=dict(rank=0,repetition=0,weight_cache=cache,report={})
    model.record_profile(scope)
    assert not cache.capture_open and len(scope['report']['actual_GPU0_VJP_inputs']['cases'])==26
    scope['repetition']=1;model.record_profile(scope)
    scope['repetition']=2;model.record_profile(scope)
    assert events==[('native',0),'start','stop',('native',1),('native',2)]


@pytest.mark.parametrize('native_failure',[False,True])
def test_close_restores_the_original_packet_observer_before_native_cleanup(monkeypatch,native_failure):
    observer_hook=lambda *args:'original'
    execution=SimpleNamespace(timed=observer_hook,repetition=1)
    def native_close():
        assert execution.timed is observer_hook,'Original observer lost ownership'
        if native_failure:raise RuntimeError('native cleanup failure')
        return 'native closed'
    execution.close=native_close
    monkeypatch.setattr(model.parent,'make_execution',lambda scope:execution)
    result=model.make_execution(dict(rank=0,report={}))
    assert result.timed is not observer_hook
    if native_failure:
        with pytest.raises(RuntimeError,match='native cleanup failure'):result.close()
    else:assert result.close()=='native closed'
    assert result.timed is observer_hook
