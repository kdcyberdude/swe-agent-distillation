"""Real SAC/custom-op replay, context ownership, shared scratch and restoration."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import small_sft_head_pair_model as candidate
import small_sft_head_pair_model_run as worker


FWD_SCHEMA = '(Tensor query, Tensor key, Tensor value) -> (Tensor, Tensor)'
BWD_SCHEMA = '(Tensor incoming, Tensor query, Tensor key, Tensor value, Tensor output, Tensor lse) -> (Tensor, Tensor, Tensor)'


class Arena:
    def __init__(self):self.values = {}
    def get(self, torch, key, shape, dtype):
        if key not in self.values:self.values[key] = torch.full(shape, 13, dtype=dtype)
        value = self.values[key]
        assert tuple(value.shape) == tuple(shape) and value.dtype == dtype
        return value


def test_shared_scratch_is_a_dense_prefix_of_three_fixed_allocations():
    base = Arena()
    arena = candidate.SharedArena(base)
    with pytest.raises(AssertionError):arena.get(torch, 'dk', (4,11,512), torch.float32)
    arena.max_length = 17
    for length in (11,17,11,17):
        for key in ('scratch','dk','dv'):
            shape = (2,4,2048,length) if key == 'scratch' else (4,length,512)
            dtype = torch.bfloat16 if key == 'scratch' else torch.float32
            value = arena.get(torch,key,shape,dtype,zero=True)
            backing = base.values[key]
            assert value.is_contiguous() and value.data_ptr() == backing.data_ptr()
            assert not value.count_nonzero()
            value.fill_(7)
            assert backing.view(-1)[:value.numel()].eq(7).all()
    assert len(base.values) == 3 and arena.calls == 12
    base.values['dk'].fill_(13)
    value = arena.get(torch,'dk',(4,11,512),torch.float32,zero=True)
    assert base.values['dk'].view(-1)[value.numel():].eq(13).all()
    with pytest.raises(AssertionError):arena.get(torch,'dk',(4,18,512),torch.float32)
    with pytest.raises(AssertionError):arena.get(torch,'dk',(4,11,512),torch.bfloat16)
    with pytest.raises(AssertionError):arena.get(torch,'unexpected',(4,11,512),torch.float32)
    assert len(base.values) == 3


class Wire:
    def __init__(self):self.closes = 0
    def close(self):self.closes += 1
    def receipt(self):return dict(progress_workers_closed=self.closes == 1)


class Frame:
    def forward(self, q, k, v):
        self.active, self.context = True, 'CPU-frame'
        return self.own.forward(q,k,v)
    def backward(self, incoming, q, k, v, y, lse):
        result = self.own.backward(incoming,q,k,v,y,lse)
        self.active, self.context = False, None
        return result


def native_forward(q,k,v):return q*k+v, q.float().sum(-1).transpose(1,2).contiguous()
def native_backward(g,q,k,v,y,lse):return g*k, g*q, g.clone()


def setup(monkeypatch):
    router = candidate.Router(torch,Arena(),0)
    monkeypatch.setattr(candidate,'HeadPair',Frame)
    wire = Wire()
    def initialize(length):
        router.length = router.peer_length = length
        router.arena.max_length = length
        router.wire, router.dist = wire, SimpleNamespace(get_backend=lambda:'nccl')
        router.partial = SimpleNamespace(proof=dict(CPU_mock=True))
    monkeypatch.setattr(router,'initialize',initialize)
    return router,wire


def test_real_selective_checkpoint_cache_reuses_seven_primal_contexts(monkeypatch):
    router,wire = setup(monkeypatch)
    primal = router.register(candidate.FORWARD,native_forward,mutates_args=(),schema=FWD_SCHEMA)
    vjp = router.register(candidate.BACKWARD,native_backward,mutates_args=(),schema=BWD_SCHEMA)
    cache = candidate.provider.load(Path(candidate.__file__).with_name('research')/'small_sft50_stream_cache.py','CPU_peer_stream_cache')
    metadata = dict(cached_output_bytes=0,max_output_bytes=32*2**20,peak_cached_output_bytes=0,
                    saved_output_bytes_total=0,cached_forward_calls=0,reused_forward_calls=0)
    layer_stats = [dict(cached_forward_calls=0,reused_forward_calls=0) for _ in range(7)]
    factories = [cache._context_factory(torch,metadata,stats) for stats in layer_stats]
    def operation(forward,backward):
        class Global(torch.autograd.Function):
            @staticmethod
            def forward(ctx,q,k,v):
                y,lse = forward(q,k,v)
                ctx.save_for_backward(q,k,v,y,lse)
                return y
            @staticmethod
            def backward(ctx,g):return backward(g,*ctx.saved_tensors)
        return Global.apply
    routed,native = operation(primal,vjp),operation(native_forward,native_backward)
    def model(x,apply,selected):
        for index in range(7):
            def layer(value):return apply(value*.5,value*.25+.01,value*.125)*.1+value
            kwargs = dict(context_fn=factories[index]) if selected else {}
            x = checkpoint(layer,x,use_reentrant=False,preserve_rng_state=False,**kwargs)
        return x
    torch.manual_seed(721)
    for dtype in (torch.bfloat16,torch.float64):
        for update in range(2):
            value = (torch.randn(1,5,8,512)*.1).to(dtype)
            actual_input,expected_input = [value.clone().requires_grad_() for _ in range(2)]
            before = router.forwards
            actual,expected = model(actual_input,routed,True),model(expected_input,native,False)
            assert torch.equal(actual,expected) and router.forwards == before+7 and len(router.stack) == 7
            incoming = torch.randn_like(actual)
            expected_gradient, = torch.autograd.grad(expected,expected_input,incoming)
            actual_gradient, = torch.autograd.grad(actual,actual_input,incoming)
            assert torch.equal(actual_gradient,expected_gradient)
            assert router.forwards == router.backwards == before+7 and not router.stack
            assert metadata['cached_output_bytes'] == 0
    assert router.peak_contexts == 7 and router.forwards == 28
    assert metadata['cached_forward_calls'] == metadata['reused_forward_calls'] == 28
    assert all(stats['cached_forward_calls'] == stats['reused_forward_calls'] == 4 for stats in layer_stats)
    router.close()
    assert wire.closes == 1 and router.receipt()['closed'] and not torch.cuda.is_initialized()


def test_wrong_backward_order_rejects_before_vjp_and_close_drains_once(monkeypatch):
    router,wire = setup(monkeypatch)
    router.bodies = {candidate.FORWARD:native_forward,candidate.BACKWARD:native_backward}
    q = torch.randn(1,5,8,512)
    first = router.forward(q,q,q)
    router.forward(q+1,q+1,q+1)
    with pytest.raises(AssertionError,match='backward order'):
        router.backward(q,q,q,q,*first)
    assert router.backwards == 0 and len(router.stack) == 2
    with pytest.raises(AssertionError,match='Unconsumed'):router.close()
    assert wire.closes == 1 and router.closed and not router.stack and router.abandoned_contexts == 2
    with pytest.raises(AssertionError,match='Missing'):router.backward(q,q,q,q,*first)


def test_binding_preserves_schemas_delegates_plain_builds_and_restores_on_error(monkeypatch,tmp_path):
    seen = []
    def custom(name,body,**kwargs):
        seen.append((name,body,kwargs))
        return body
    monkeypatch.setattr(torch.library,'custom_op',custom)
    def build(actual,*,arena,register,**kwargs):
        if register:
            assert isinstance(arena,candidate.SharedArena)
            actual.library.custom_op(candidate.FORWARD,native_forward,mutates_args=(),schema=FWD_SCHEMA)
            actual.library.custom_op(candidate.BACKWARD,native_backward,mutates_args=(),schema=BWD_SCHEMA)
        return SimpleNamespace(proof=dict(original_body=True),attention='original-attention')
    monkeypatch.setattr(candidate.provider,'build',build)
    with candidate.binding(torch,output=tmp_path/'normal'):
        plain = candidate.provider.build(torch,arena=Arena(),register=False,column_output=False)
        assert plain.proof == dict(original_body=True) and not seen
        routed = candidate.provider.build(torch,arena=Arena(),register=True,column_output=False)
        assert routed.attention == plain.attention and routed.proof['original_body']
        assert [row[0] for row in seen] == [candidate.FORWARD,candidate.BACKWARD]
        assert [row[2] for row in seen] == [dict(mutates_args=(),schema=FWD_SCHEMA),dict(mutates_args=(),schema=BWD_SCHEMA)]
    assert candidate.provider.build is build
    with pytest.raises(ValueError,match='native model failure'):
        with candidate.binding(torch,output=tmp_path/'failed'):raise ValueError('native model failure')
    assert candidate.provider.build is build and not torch.cuda.is_initialized()


def test_provider_restores_even_if_transport_close_raises(monkeypatch,tmp_path):
    class FailedRouter:
        def __init__(self,*args):
            self.arena,self.register,self.closed = object(),lambda *args,**kwargs:None,False
        def close(self):raise RuntimeError('transport close failed')
        def receipt(self):return dict(constructed=True,closed=False)
    monkeypatch.setattr(candidate,'Router',FailedRouter)
    def build(*args,**kwargs):return SimpleNamespace(proof={})
    monkeypatch.setattr(candidate.provider,'build',build)
    with pytest.raises(RuntimeError,match='transport close failed'):
        with candidate.binding(torch,output=tmp_path):candidate.provider.build(torch,arena=object(),register=True,column_output=False)
    assert candidate.provider.build is build


@pytest.mark.parametrize('close_fails',[False,True])
def test_native_default_group_teardown_closes_IPC_first_and_always_destroys(monkeypatch,tmp_path,close_fails):
    events = []
    class NativeRouter:
        def __init__(self,*args):
            self.arena,self.register,self.closed = object(),lambda *args,**kwargs:None,False
        def close(self):
            assert not self.closed
            events.append('IPC-close-before-default-destroy')
            self.closed = True
            if close_fails:raise ValueError('close failure')
        def receipt(self):return dict(constructed=True,closed=self.closed)
    monkeypatch.setattr(candidate,'Router',NativeRouter)
    def build(*args,**kwargs):return SimpleNamespace(proof={})
    def destroy(group=None):events.append(('default-destroy',group))
    monkeypatch.setattr(candidate.provider,'build',build)
    monkeypatch.setattr(torch.distributed,'destroy_process_group',destroy)
    def run():
        with candidate.binding(torch,output=tmp_path) as state:
            candidate.provider.build(torch,arena=object(),register=True,column_output=False)
            torch.distributed.destroy_process_group()
            assert state['closed_before_default_group_destroy'] and state['default_group_destroy_calls'] == 1
    if close_fails:
        with pytest.raises(ValueError,match='close failure'):run()
    else:run()
    assert events == ['IPC-close-before-default-destroy',('default-destroy',None)]
    assert candidate.provider.build is build and torch.distributed.destroy_process_group is destroy


def test_worker_composition_closes_wire_before_native_arena():
    source = Path(candidate.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    compile(changed,'peer-model-worker','exec')
    assert changed.index('compressed.binding(torch, output=output') < changed.index('peer_model.binding(torch, output=output)') < changed.index('norm_rope.binding(torch, gemma')
    assert 'observe=False' in changed and "'../small_sft_compressed_mlp_scratch_cache.py'" in changed
    assert 'small_sft_projection_cache.py' not in changed and 'small_sft_late_roots_cache.py' not in changed
