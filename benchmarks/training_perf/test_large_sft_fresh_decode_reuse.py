from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_decode_reuse_model as model
from benchmarks.training_perf.test_large_sft_marlin_resident_cache import RawOwner,Tensor,spec


def test_original_worker_selective_VJP_and_all_native_ownership_instructions_survive():
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.worker.__globals__=={**model.parent.worker.__globals__,'_make_execution':model.make_execution,'_resident':model.worker.__globals__['_resident']}
    assert model.NativeCache.matmul is model.OriginalCache.matmul
    assert model.native_decode.__code__ is model.OriginalCache.decode.__code__
    assert model.native_decode.__globals__['decoder'] is model.decoder
    assert model.make_native.__globals__['execute_native'] is model.parent.native_execution
    assert len(model.GPU_MLP)==31 and 3 not in model.GPU_MLP
    assert model.weights.__wrapped__.__globals__['native_binding'] is model.native_binding
    for name in ('__init__','decode','report'):
        changed=model.reuse_source(name);after='_native_'+name+'(self,';before='super().'+name+'('
        assert changed.replace(after,before)==model.textwrap.dedent(model.inspect.getsource(getattr(model.reuse.Cache,name)))
    original=model.binding_source().replace('        _release(cache)\n','',1)
    assert original==model.original_model.weight_source()
    scope=dict(model.old_binding.__globals__);exec(compile(original,'original_binding','exec'),scope)
    assert scope['binding'].__wrapped__.__code__.co_code==model.old_binding.__code__.co_code


@pytest.fixture
def cache_setup(monkeypatch):
    owner=RawOwner();owner.torch.bfloat16='2';owner.ready=True
    owner.torch.cuda.current_stream=lambda _:SimpleNamespace(cuda_stream=owner.stream_id,synchronize=owner.join,query=lambda:owner.ready)
    monkeypatch.setattr(model.reuse.parent.decoder,'tables',lambda torch,device:(Tensor((1024,),4,device),Tensor((64,),4,device)))
    calls=[]
    def decode(*args,**kwargs):calls.append(kwargs);return Tensor((kwargs['n'],kwargs['k']),2,owner.device)
    monkeypatch.setattr(model.decoder,'decode',decode)
    def make(cap=8192):
        cache=model.Cache(owner,[0],6912,3,selected_stems=['q'],resident_cap_bytes=cap)
        owner.native._native_prepared=cache
        return cache
    return owner,make,calls


def test_only_selected_frozen_words_are_reused_and_cap_rejects_before_decode(cache_setup):
    owner,make,calls=cache_setup
    with pytest.raises(AssertionError,match='byte cap'):make(8191)
    assert not calls and not owner.loads
    cache=make();weight=cache.decode(spec())
    assert cache.decode(spec()) is weight and cache.resident_hits==1 and cache.resident_misses==1
    assert cache.decode(spec('k')) is not cache.decode(spec('k')) and len(calls)==3
    owner.ready=False
    with pytest.raises(AssertionError,match='final stream join'):cache.release_resident_after_join()
    assert cache.resident_bytes==8192
    owner.ready=True;cache.release_resident_after_join()
    assert not cache.resident and cache.resident_released_bytes==8192


@pytest.mark.parametrize('fault',['decoded','prepared','indices','generation','stream','checkpoint_shape'])
def test_recomposed_cache_retains_every_original_readonly_guard(cache_setup,fault):
    owner,make,_=cache_setup;cache=make();weight=cache.decode(spec())
    if fault=='decoded':weight._version+=1
    elif fault=='prepared':next(iter(cache.values.values()))[0][0]._version+=1
    elif fault=='indices':cache.indices[0]._version+=1
    elif fault=='generation':owner.generation+=1
    elif fault=='stream':owner.stream_id+=1
    else:owner.shapes['immutable','k']=(128,64)
    with pytest.raises(AssertionError):cache.decode(spec())


def test_actual_lookahead_binding_enables_GPU2_only_and_restores_native_prepare(monkeypatch):
    roots=model.lookahead.roots;original=lambda self,state,start:{'unchanged':start}
    monkeypatch.setattr(roots.Roots,'prepare',original)
    namespace=model.lookahead_binding.__wrapped__.__globals__
    monkeypatch.setitem(namespace,'enqueue',lambda plan,current,start:dict(fields=2,bytes=128,reads=1))
    class Plan:
        indices=[0,1,2];data={};roots={}
    for rank in range(6):
        with model.lookahead_binding(rank=rank) as proof:
            assert proof['enabled']==(rank==2)
            assert roots.Roots.prepare(Plan(),None,1024)=={'unchanged':1024}
        assert proof['restored'] and not proof['failed'] and roots.Roots.prepare is original
        assert len(proof['contexts'])==int(rank==2)
    changed=model.lookahead_source()
    assert changed.replace('if rank!=2:','if rank==2:',1).replace('enabled=rank==2','enabled=rank!=2',1)==model.inspect.getsource(model.lookahead.binding.__wrapped__)


@pytest.mark.parametrize('failure',[None,'construct','close'])
def test_execution_closes_lookahead_inside_original_worker_publication(monkeypatch,failure):
    events=[]
    @contextmanager
    def binding(*,rank):
        proof=dict(restored=False);events.append('enter')
        try:yield proof
        finally:proof['restored']=True;events.append('restore')
    def native(scope):
        if failure=='construct':raise RuntimeError('construct')
        def close():
            events.append('native_close')
            if failure=='close':raise RuntimeError('close')
            return 'native_result'
        return SimpleNamespace(close=close)
    monkeypatch.setattr(model,'lookahead_binding',binding);monkeypatch.setattr(model,'native_execution',native)
    scope=dict(rank=2,report={})
    if failure:
        with pytest.raises(RuntimeError,match=failure):model.make_execution(scope).close()
    else:assert model.make_execution(scope).close()=='native_result'
    assert scope['report']['GPU2_host_field_lookahead']['restored'] and events[-1]=='restore'


def test_recipe_mutations_reject_before_any_GPU_or_component_evaluation(monkeypatch):
    old=dict(token_GPU_MLP=list(model.GPU_MLP),updates=2,cost={'host':164},operation={'targets':2027})
    monkeypatch.setattr(model,'reference',lambda ref:old)
    monkeypatch.setattr(model.parent,'validate_plan',lambda plan:None)
    for key,value in [('updates',3),('cost',{'host':165}),('operation',{'targets':2028}),('token_GPU_MLP',list(model.GPU_MLP)+[3]),('surprise',True)]:
        with pytest.raises(AssertionError):model.validate_plan({**old,'reuse_control_plan':'old',key:value})


@pytest.mark.parametrize('fail_join',[False,True])
def test_actual_binding_retirement_keeps_frozen_weights_until_successful_join(cache_setup,monkeypatch,fail_join):
    owner,_,_=cache_setup;namespace=model.native_binding.__wrapped__.__globals__;base=model.reuse.parent.parent
    proof=dict(native_CUDA_repack_and_BF16_word_semantics_passed=True,complete=True,all_decode_cost_gates_passed=False,passed=False,job=dict(path='job',sha256='pin'))
    monkeypatch.setattr(base.vjp.base,'sha',lambda path:'pin')
    monkeypatch.setattr(base.vjp.base,'read',lambda path:proof if path=='operation' else dict(source_sha256={namespace['decoder'].__file__:'pin'}))
    class Function:
        backward=staticmethod(lambda *args:None)
    original=Function.__dict__['backward'];changed=staticmethod(lambda *args:None)
    monkeypatch.setitem(namespace,'replacement',lambda policy,cache:(Function,original,changed))
    monkeypatch.setitem(namespace,'Cache',lambda owner,layers,cap,rank:model.Cache(owner,layers,cap,rank,selected_stems=['q'],resident_cap_bytes=8192))
    def run():
        with model.native_binding(None,owner,[0],6912,rank=2,operation=dict(path='operation',sha256='pin')) as cache:
            cache.decode(spec());owner.fail_join=fail_join
            joined=owner.join
            def join():assert cache.resident_bytes==8192 and cache.resident;joined()
            owner.join=join
        return cache
    if fail_join:
        with pytest.raises(RuntimeError,match='join failed'):run()
        cache=namespace['FAILED'][-1]
        assert cache.failed and not cache.closed and cache.resident_bytes==8192 and cache.values and cache.indices
        assert owner.native._native_prepared is cache and Function.__dict__['backward'] is changed
    else:
        cache=run();assert cache.closed and not cache.resident and cache.resident_released_bytes==8192 and not cache.values
        assert Function.__dict__['backward'] is original


def test_reader_keeps_original_full_model_and_packet_closure():
    from benchmarks.training_perf import large_sft_fresh_decode_reuse_readout as reader
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_async.__globals__['read_model'] is reader.read_model
    assert reader.read_completion.__globals__['read_async'] is reader.read_async
