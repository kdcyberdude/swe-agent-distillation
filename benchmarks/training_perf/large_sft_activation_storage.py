"""Exact CPU group boundaries and GPU-specific decoder graph retention.

Only NativeGroup's saved hidden boundary is copied to pinned CPU memory.
Decoder arithmetic, parameter objects, token ownership and group gates stay fixed.
"""
from contextlib import contextmanager
import inspect
import linecache
from types import FunctionType, MethodType, SimpleNamespace

try:
    from . import large_sft_saved_global as saved
    from . import large_sft_mlp_replay as mlp
    from . import large_sft_mlp_vjp_replay as vjp
except ImportError:
    import large_sft_saved_global as saved
    import large_sft_mlp_replay as mlp
    import large_sft_mlp_vjp_replay as vjp


def selection(rank, per_group):
    assert rank in range(6) and per_group in (3, 4)
    if per_group == 4:
        return tuple(range(60))
    # Keep every expensive global decoder graph; replay one local per group.
    return tuple(i for start in range(0, 60, 4) for i in range(start, start+4)
                 if i != next(j for j in range(start, start+4) if j % 6 != 5))


def saved_provider(indices):
    assert len(indices) in (45, 60) and len(set(indices)) == len(indices)
    grouped = FunctionType(saved.grouped_forward.__code__, {**vars(saved), 'SAVED': indices}, 'grouped_forward')
    @contextmanager
    def binding(policy, weights, *, enabled=False):
        function = FunctionType(saved.binding.__wrapped__.__code__,
                               {**vars(saved), 'SAVED': indices}, 'binding')
        function.__kwdefaults__ = saved.binding.__wrapped__.__kwdefaults__
        with contextmanager(function)(policy, weights, enabled=enabled) as stats:
            stats.update(selection='exact_decoder_graphs', global_layers=sum(i % 6 == 5 for i in indices))
            yield stats
    return SimpleNamespace(grouped_forward=grouped, binding=binding)


def offload_scheduler(scheduler):
    function = scheduler.checkpoint_function
    source = inspect.getsource(function)
    before = '        return NativeGroup.apply(hidden, start, run_group, *(p for _, p in by_start[start]))\n'
    after = ('        with torch.autograd.graph.save_on_cpu(pin_memory=True):\n'
             '    ' + before)
    assert source.count(before) == 1
    namespace = dict(function.__globals__)
    changed = source.replace(before, after, 1)
    filename = __file__ + ':root_boundary'
    linecache.cache[filename] = (len(changed), None, changed.splitlines(True), filename)
    exec(compile(changed, filename, 'exec'), namespace)
    scheduler.checkpoint_function = namespace[function.__name__]
    return scheduler


def expand_transport_bound(transport):
    # Default22GiB remains on4090; the pinned plan allows28GiB only on5090.
    original = transport.GPUTransport.__init__
    source = inspect.getsource(original)
    import textwrap
    source = textwrap.dedent(source)
    assert source.count('allocator_cap_bytes <= 22 * 2**30') == 1
    namespace = dict(original.__globals__)
    exec(compile(source.replace('allocator_cap_bytes <= 22 * 2**30',
                               'allocator_cap_bytes <= 28 * 2**30', 1), __file__ + ':transport_cap', 'exec'), namespace)
    transport.GPUTransport.__init__ = namespace['__init__']
    return transport


@contextmanager
def mlp_binding(policy, torch, weights, *, enabled=False):
    assert enabled is True
    stats = dict(restored=False, replay_hits=0, native_input_checks=0,
                 cache_disabled=True, unused_backward_down_outputs_removed=True)
    restores = []
    for layer in policy.text_model.layers:
        module = layer.mlp
        assert all(not p.requires_grad for p in module.parameters())
        original = module.forward
        operation = mlp.function(torch, module, original, lambda inputs, compute:compute())
        def derivative(ctx, incoming, _module=module):
            assert not torch.is_grad_enabled()
            (inputs,) = ctx.saved_tensors
            result = torch.empty_like(inputs)
            for start in range(0, inputs.shape[-2], 1024):
                with torch.enable_grad(), vjp.down_vjp_only(torch, _module, weights):
                    part = inputs[...,start:start+1024,:].detach().requires_grad_()
                    value = _module._original_forward(_module, part)
                    gradient, = torch.autograd.grad(value, part, incoming[...,start:start+1024,:])
                result[...,start:start+1024,:].copy_(gradient)
            return result
        operation.backward = staticmethod(derivative)
        def forward(_module, inputs, _operation=operation, _original=original):
            return _operation.apply(inputs) if torch.is_grad_enabled() and inputs.requires_grad else _original(inputs)
        replacement = MethodType(forward, module)
        module.forward = replacement
        restores.append((module, original, replacement))
    try:
        yield stats
    finally:
        for module, original, replacement in reversed(restores):
            assert module.forward is replacement
            module.forward = original
        stats['restored'] = True
    if weights.backend.owner.device.type == 'cuda':
        torch.cuda.empty_cache()


def head_forward(torch, head, stats):
    def forward(_head, states):
        assert _head is head and not head.weight.requires_grad and head.bias is None
        matrix = head.weight.to(device=states.device, non_blocking=True)
        stats['head_transfers'] += 1
        return torch.nn.functional.linear(states, matrix, None)
    return MethodType(forward, head)


def model_inputs(context):
    inputs = context['inputs']
    if 'inputs_embeds' not in inputs:
        return inputs
    # Fresh leaf per objective, as in the original embedding lookup; do not
    # retain an unused embedding .grad across optimizer updates.
    return dict(inputs_embeds=inputs['inputs_embeds'].detach().requires_grad_(context['input_requires_grad']))


@contextmanager
def head_binding(policy, torch, ids, *, rank):
    stats = dict(offloaded=rank in (2,3,4), head_transfers=0, restored=False)
    if not stats['offloaded']:
        try:
            yield dict(inputs=dict(input_ids=ids.unsqueeze(0)), stats=stats)
        finally:
            stats['restored'] = True
        return
    head = policy.lm_head
    weight = head.weight
    device = weight.device
    assert weight is policy.text_model.embed_tokens.weight and not weight.requires_grad
    assert device.type == 'cuda' and head.bias is None and policy.text_model.hidden_size_per_layer_input == 0
    old = head.forward
    with torch.no_grad():
        embeddings = policy.text_model.embed_tokens(ids.unsqueeze(0))
        # The existing input-gradient hook may mark this frozen lookup's
        # output as a leaf requiring grad. Preserve that original requirement.
        assert embeddings.is_leaf and embeddings.grad_fn is None
        host = torch.empty_like(weight, device='cpu', pin_memory=True)
        host.copy_(weight, non_blocking=False)
        weight.data = host
    stats['host_weight_bytes'] = host.numel()*host.element_size()
    replacement = head_forward(torch, head, stats)
    head.forward = replacement
    torch.cuda.empty_cache()
    try:
        yield dict(inputs=dict(inputs_embeds=embeddings.detach()),
                   input_requires_grad=embeddings.requires_grad, stats=stats)
    finally:
        assert head.forward is replacement and head.weight is weight
        head.forward = old
        with torch.no_grad():
            weight.data = host.to(device=device, non_blocking=False)
        assert weight is policy.text_model.embed_tokens.weight and weight.device == device
        stats['restored'] = True
