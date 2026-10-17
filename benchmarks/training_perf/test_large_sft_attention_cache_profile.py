from contextlib import contextmanager
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_attention_cache_profile as profile


def test_frozen_profile_preserves_returns_and_owned_callbacks(monkeypatch):
    owner = SimpleNamespace(native=SimpleNamespace(_native_forward=lambda x,spec:x),torch=object())
    def make_function(owner):
        class OwnerFixedBase:
            @staticmethod
            def forward(ctx,x):return owner.native
            @staticmethod
            def backward(ctx,incoming):
                assert owner is not None
                return incoming
        return OwnerFixedBase
    function = make_function(owner)
    def module_forward(*args):return function
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(
        down_proj=SimpleNamespace(forward=module_forward)))]))
    transport = profile.parent.base.load(profile.parent.base.RESEARCH/
        'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py','profile_transport_CPU')
    owner.raw = lambda *args:None
    backend = object.__new__(transport.GPUTransport)
    backend.owner,backend.original_raw = owner,owner.raw
    backend.failed,backend.replacement,backend.rows = False,None,{}
    @contextmanager
    def vjp(layer):yield
    weights = SimpleNamespace(backend=backend,failed=False,cursor=SimpleNamespace(window=None),vjp=vjp)
    class Timer:
        events = []
        def __init__(self,*args):pass
        @contextmanager
        def region(self,label):yield
        def read(self):return []
    monkeypatch.setattr(profile.events,'Timings',Timer)
    monkeypatch.setattr(profile,'REPORTS',[])
    old_backward = function.__dict__['backward']
    old_forward = owner.native._native_forward
    spec = dict(layer=2,stem='model.language_model.layers.2.mlp.down_proj')
    incoming = SimpleNamespace(shape=(1,1024,5376))
    with profile.phase_scope(policy,weights):
        with weights.backend.binding(function,weights):
            assert function.backward(SimpleNamespace(spec=spec,owner_generation=7),incoming) is incoming
            assert owner.native._native_forward(incoming,spec) is incoming
    assert function.__dict__['backward'] is old_backward
    assert owner.native._native_forward is old_forward
    assert profile.ACTIVE_TIMER is None
    assert profile.REPORTS[0]['frozen_VJP_order'] == [dict(layer=2,stem='down_proj',shape=[1,1024,5376],owner_generation=7)]
    assert profile.REPORTS[0]['closed']


def test_runner_clone_preserves_optional_profile_default(monkeypatch):
    def original(plan,bridge,provider,profile=None):return plan,bridge,provider,profile
    monkeypatch.setattr(profile.parent,'make_run',original)
    assert profile.make_run(1,2,3) == (1,2,3,None)
