import inspect
import textwrap
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_global47_cache as m


def test_binding_restores_original_constructors_and_root_policy_after_failure():
    stage=m.mixed.Stage.__init__;global_init=m.static._initialize;read=m.roots.Roots.read_host
    with pytest.raises(RuntimeError,match='stage failed'):
        with m.binding() as proof:
            assert m.mixed.Stage.__init__ is not stage and m.static._initialize is not global_init
            assert m.roots.BOUND and m.roots.Roots.read_host is read
            assert proof['root_anchor_finish_dispatch']=='active_layer_cache'
            with pytest.raises(AssertionError):
                with m.binding():pass
            raise RuntimeError('stage failed')
    assert m.mixed.Stage.__init__ is stage and m.static._initialize is global_init
    assert not m.roots.BOUND and proof['restored'] and proof['global47_source_binding_restored']


def test_fixed_swap_conserves_count_and_actual_root_host_payload_budget():
    before=(4,6,7,8,13,14,15,16,18,19,24,25,26,27,28,34,36,37,38,39,40,42,43,44,45,46,54,55,56,57,58)
    after=m.swap(before)
    assert len(before)==len(after)==31 and set(before)^set(after)=={46,47}
    def host_bytes(indices):
        return 35*1024*2*sum(sum(w for _,w in m.roots.host_fields(41,i,i in indices)) for i in range(41,48))
    assert host_bytes(before)==host_bytes(after)
    for invalid in ((42,43,44,45),after,(*before,46)):
        with pytest.raises(AssertionError):m.swap(invalid)


def test_transformed_stage_uses_live_root_pool_binding_not_stale_raw_layout():
    original=m.mixed.host_pool
    with m.binding():
        # Root binding's wrapper closes over the transformed constructor.
        closure=inspect.getclosurevars(m.mixed.Stage.__init__).nonlocals
        transformed=closure['original_stage_init']
        assert transformed.__globals__ is vars(m.mixed)
        assert transformed.__globals__['host_pool'] is m.mixed.host_pool
        assert m.mixed.host_pool is not original
    assert m.mixed.host_pool is original


@pytest.mark.parametrize('index,cached',[(47,True),(47,False),(41,False),(46,False)])
def test_global_constructor_forwards_cache_flag_pool_document_and_original_provider(index,cached):
    calls=[];pool=SimpleNamespace(copy_stream=object())
    def select(torch,device,pools,actual,flag):
        calls.append(('pool',actual,flag));return pool
    def cache(torch,device,stream,**kwargs):
        calls.append(('cache',stream,kwargs));return SimpleNamespace(stream=stream)
    def original(self,*args,GPU_MLP=False):
        calls.append(('provider',_global_provider))
        self.values=values.Cache(args[0],object(),object(),GPU_MLP=GPU_MLP)
    # Supply a constructor whose globals match the native constructor seam.
    native=type(original)(original.__code__,{**original.__globals__,'calls':calls},'__init__',original.__defaults__,original.__closure__)
    namespace={**m.static._initialize.__globals__,
        'local':SimpleNamespace(select_pool=select,cache=SimpleNamespace(Cache=cache,values=SimpleNamespace())),
        'packing':SimpleNamespace(GlobalLayer=SimpleNamespace(__init__=native)),
        'attention':SimpleNamespace(provider=object())}
    exec(compile(m.global_source(),'<global47_constructor_test>','exec'),namespace)
    layer=SimpleNamespace();namespace['__init__'](layer,object(),object(),index,pools={},document=3,GPU_MLP=cached)
    assert calls[0]==('provider',namespace['attention'].provider)
    assert calls[1]==('pool',index,cached)
    assert calls[2]==('cache',pool.copy_stream,dict(pool=pool,document=3,GPU_MLP=cached))
    assert layer.stream is pool.copy_stream


def test_other_global_cache_sites_rejected_before_allocation():
    namespace=dict(m.static._initialize.__globals__)
    exec(compile(m.global_source(),'<global47_allowlist_test>','exec'),namespace)
    for index in (5,11,17,23,29,35,41,53,59):
        with pytest.raises(AssertionError):
            namespace['__init__'](object(),object(),object(),index,pools={},document=0,GPU_MLP=True)


def test_source_changes_invert_exactly_and_retain_static_KV_and_native_math():
    assert 'all(index%6!=5 or index==47 for index in GPU_MLP)' in m.stage_source()
    assert 'verify_native_base=verify_native_base' in m.stage_source()
    assert "'_global_provider':attention.provider" in m.global_source()
    assert 'self.alias_site=KV_pools[index]' in textwrap.dedent(inspect.getsource(m.static.GlobalLayer.__init__))
    with pytest.raises(AssertionError):m.replace('drifted',[('expected','changed')])
