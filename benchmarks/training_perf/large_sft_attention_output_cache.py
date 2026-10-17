"""Retain original O outputs; preserve native autograd during recomputation.

The warm objective recomputes and checks every cached O bit. Later objectives
skip only attention/O forward replay. Q/K/V and all native VJPs remain intact.
"""
import ast
from contextlib import contextmanager
import inspect
import textwrap
from types import MethodType,SimpleNamespace

try:
    from . import large_sft_lossless_boundary as codec
    from . import large_sft_pinned_arena as arena
except ImportError:
    import large_sft_lossless_boundary as codec
    import large_sft_pinned_arena as arena

GPU_LAYERS = tuple(i for i in range(60) if i%6 != 5)[-12:]
CPU_LIMIT = 54*arena.SLAB_BYTES
GPU_LIMIT = 4*2**30
ACTIVE = None
REPORTS = []


def validate_attention_source(source):
    function = ast.parse(textwrap.dedent(source)).body[0]
    assert [ast.unparse(s) for s in function.body[-3:]] == [
        'attn_output = attn_output.reshape(*input_shape, -1).contiguous()',
        'attn_output = self.o_proj(attn_output)',
        'return (attn_output, attn_weights)'], 'Only reshape and frozen O may consume attention Y'


class Cache:
    def __init__(self,torch,weights,plan):
        self.torch,self.weights = torch,weights
        self.rank = weights.backend.owner.device.index
        self.tokens = plan['operation']['actual_tokens'][self.rank]
        self.objective = len(REPORTS)
        assert self.objective < 3
        self.layer = None
        self.entries = {}
        self.pool = arena.PinnedArena(torch)
        self.gpu_bytes = 0
        self.active_O = None
        self.row_offset = 0
        self.original_native = weights.backend.owner.native._native_forward
        self.stats = dict(objective=self.objective,rank=self.rank,stored_layers=[],restored_layers=[],
            CPU_layers=0,GPU_layers=0,GPU_peak_payload_bytes=0,core_forward_skips=0,
            native_O_forward_skips=0,warm_O_elements_checked=0,warm_O_calls_checked=0,
            closed=False,failed=True,extra_replay_useful_FLOPs=0)
        REPORTS.append(self.stats)

    @property
    def stage(self):return self.weights.cursor.stage

    def put(self,layer,value):
        assert layer not in self.entries and not self.torch.is_grad_enabled()
        assert tuple(value.shape) == (1,self.tokens,5376) and value.dtype == self.torch.bfloat16
        assert value.is_contiguous()
        version = value._version
        if layer in GPU_LAYERS:
            size = value.numel()*value.element_size()
            assert self.gpu_bytes+size <= GPU_LIMIT, 'Prospective O-cache GPU payload cap'
            self.entries[layer] = ('gpu',value.detach().clone())
            self.gpu_bytes += size
            self.stats['GPU_peak_payload_bytes'] = max(self.stats['GPU_peak_payload_bytes'],self.gpu_bytes)
            self.stats['GPU_layers'] += 1
        else:
            encoded,metadata = codec.encode(self.torch,value)
            needed = self.pool.stored_bytes+encoded.numel()
            assert ((needed+arena.SLAB_BYTES-1)//arena.SLAB_BYTES)*arena.SLAB_BYTES <= CPU_LIMIT, 'Prospective O-cache pinned-slab cap'
            self.entries[layer] = ('cpu',(self.pool.store(encoded),metadata))
            self.stats['CPU_layers'] += 1
        assert value._version == version
        self.stats['stored_layers'].append(layer)

    def take(self,layer):
        kind,value = self.entries.pop(layer)
        if kind == 'gpu':
            self.gpu_bytes -= value.numel()*value.element_size()
            return value
        pieces,metadata = value
        device = self.weights.backend.owner.device
        return codec.decode(self.torch,arena.load(self.torch,pieces,device),metadata)

    def projection(self,inputs,spec):
        if self.stage != 'recompute' or not spec['stem'].endswith('.o_proj'):
            return self.original_native(inputs,spec)
        assert spec['layer'] == self.layer and self.active_O is not None
        assert spec['shape'][0] == 5376 and inputs.dtype == self.torch.bfloat16
        count = inputs.numel()//inputs.shape[-1]
        end = self.row_offset+count
        assert end <= self.tokens
        shape = (*inputs.shape[:-1],5376)
        result = self.active_O.reshape(-1,5376)[self.row_offset:end].reshape(shape).clone(memory_format=self.torch.contiguous_format)
        if self.objective == 0:
            actual = self.original_native(inputs,spec)
            assert actual.shape == result.shape and actual.stride() == result.stride()
            assert self.torch.equal(actual.view(self.torch.int16),result.view(self.torch.int16)), 'Warm cached O output differs from original recomputation'
            self.stats['warm_O_elements_checked'] += result.numel()
            self.stats['warm_O_calls_checked'] += 1
        else:self.stats['native_O_forward_skips'] += 1
        self.row_offset = end
        return result

    def output(self,original,layer,inputs):
        if self.stage == 'forward':
            value = original(inputs)
            self.put(layer,value)
            return value
        assert self.stage == 'recompute' and self.active_O is None
        self.active_O = self.take(layer)
        self.row_offset = 0
        try:
            value = original(inputs)  # Keep original OwnerFixedBase.apply calls.
            assert self.row_offset == self.tokens
            self.stats['restored_layers'].append(layer)
            return value
        finally:self.active_O = None

    def finish(self):
        assert self.stats['stored_layers'] == list(range(60))
        assert self.stats['restored_layers'] == list(reversed(range(60)))
        assert not self.entries and self.gpu_bytes == 0 and self.active_O is None
        assert self.stats['CPU_layers'] == 48 and self.stats['GPU_layers'] == 12
        assert self.stats['core_forward_skips'] == (0 if self.objective == 0 else 60)
        if self.objective == 0:assert self.stats['warm_O_elements_checked'] == 60*self.tokens*5376
        self.pool.release()
        self.stats.update(closed=True,failed=False,pinned_arena=self.pool.report())


def wrap_provider(provider):
    def create(torch,*,enabled=False):
        core = provider.create(torch,enabled=enabled)
        original = core.forward
        def forward(q,k,v,window):
            state = ACTIVE
            if state is None or state.stage != 'recompute' or state.objective == 0:
                return original(q,k,v,window)
            assert state.layer is not None and state.layer in state.entries
            core.validate(q,k,v,window=window)
            assert q.shape[2] == state.tokens
            state.stats['core_forward_skips'] += 1
            return torch.zeros((1,q.shape[2],q.shape[1],q.shape[3]),device=q.device,dtype=q.dtype)
        core.forward = forward
        return core
    return SimpleNamespace(**{**vars(provider),'create':create})


@contextmanager
def binding(policy,weights,plan):
    global ACTIVE
    assert ACTIVE is None
    torch = weights.backend.owner.torch
    layers = policy.text_model.layers
    assert len(layers) == 60
    validate_attention_source(inspect.getsource(type(layers[0].self_attn).forward))
    state = Cache(torch,weights,plan)
    restores = []
    native = weights.backend.owner.native
    original_native = native._native_forward
    replacement_native = state.projection
    native._native_forward = replacement_native
    ACTIVE = state
    for index,layer in enumerate(layers):
        module = layer.self_attn
        assert module.o_proj.bias is None and not any(p.requires_grad for p in module.o_proj.parameters())
        original = module.forward
        def attention(_module,*args,_index=index,_original=original,**kwargs):
            assert state.layer is None
            state.layer = _index
            try:return _original(*args,**kwargs)
            finally:state.layer = None
        replacement = MethodType(attention,module)
        module.forward = replacement
        restores.append((module,original,replacement))
        output = module.o_proj
        original = output.forward
        def projection(_module,inputs,_index=index,_original=original):
            assert state.layer == _index
            return state.output(_original,_index,inputs)
        replacement = MethodType(projection,output)
        output.forward = replacement
        restores.append((output,original,replacement))
    try:
        yield state.stats
        state.finish()
    finally:
        if state.stats['closed']:
            assert native._native_forward is replacement_native
            native._native_forward = original_native
            for module,original,replacement in reversed(restores):
                assert module.forward is replacement
                module.forward = original
            ACTIVE = None
        # Failed scopes retain cached buffers and owned callbacks for teardown.
