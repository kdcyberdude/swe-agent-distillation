"""Scoped SM89 cuBLASLt gate/up VJPs, with full native warm byte checks."""
import ast
from contextlib import contextmanager
import inspect
import textwrap
from types import FunctionType,MethodType

try:
    from . import large_sft_native_lt_rows_probe as operation
except ImportError:
    import large_sft_native_lt_rows_probe as operation

REPORTS = []
BEFORE = 'grad_input = grad_output.reshape(-1, weight.shape[0]).matmul(weight)'
AFTER = 'grad_input = _mlp_gemm(ctx, grad_output, weight)'


def specialize(original, gemm):
    source = textwrap.dedent(inspect.getsource(original))
    node = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef))
    source = ast.get_source_segment(source,node)
    assert source.count(BEFORE) == 1
    changed = source.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1) == source
    closure = inspect.getclosurevars(original)
    namespace = {**original.__globals__,**closure.nonlocals,'_mlp_gemm':gemm}
    exec(compile(changed,__file__+':owned_backward','exec'),namespace)
    return namespace['backward']


def closure_replace(function,name,value):
    def cell(value):return (lambda:value).__closure__[0]
    assert function.__code__.co_freevars.count(name) == 1
    cells = tuple(cell(value) if key == name else existing
        for key,existing in zip(function.__code__.co_freevars,function.__closure__))
    return FunctionType(function.__code__,function.__globals__,function.__name__,
        function.__defaults__,cells)


@contextmanager
def scope(policy,weights,plan):
    owner = weights.backend.owner
    torch = owner.torch
    rank = owner.device.index
    index = len(REPORTS)
    assert index < 3
    function = inspect.getclosurevars(policy.text_model.layers[-1].mlp.down_proj.forward).nonlocals['function']
    assert inspect.getclosurevars(function.forward).nonlocals['owner'] is owner
    row = dict(objective=index,rank=rank,eligible_calls=0,native_fallback_calls=0,
        native_warm_calls_checked=0,native_warm_elements_checked=0,closed=False,failed=False)
    REPORTS.append(row)
    original_binding = weights.backend.binding
    def gemm(ctx,gradient,weight):
        incoming = gradient.reshape(-1,weight.shape[0])
        eligible = (rank in (2,3,4) and incoming.shape[0] == 1024
            and tuple(weight.shape) == (21504,5376)
            and ctx.spec['stem'].split('.')[-1] in ('gate_proj','up_proj'))
        if not eligible:
            row['native_fallback_calls'] += 1
            return incoming.matmul(weight)
        assert incoming.dtype == weight.dtype == torch.bfloat16
        row['eligible_calls'] += 1
        native = incoming.matmul(weight) if index == 0 else None
        result = operation.matmul(torch,incoming,weight)
        if index == 0:
            assert torch.equal(native.view(torch.int16),result.view(torch.int16)), 'SM89 gate/up native warm BF16 bytes differ'
            row['native_warm_calls_checked'] += 1
            row['native_warm_elements_checked'] += result.numel()
        return result
    @contextmanager
    def leased(_backend,selected,current_weights):
        assert selected is function and current_weights is weights
        with original_binding(selected,current_weights) as stats:
            descriptor = function.__dict__['backward']
            guarded = descriptor.__func__
            native = inspect.getclosurevars(guarded).nonlocals['backward']
            assert isinstance(native,staticmethod)
            assert inspect.getclosurevars(native.__func__).nonlocals['owner'] is owner
            changed = specialize(native.__func__,gemm)
            replacement = staticmethod(closure_replace(guarded,'backward',staticmethod(changed)))
            function.backward = replacement
            try:yield stats
            finally:
                assert function.__dict__['backward'] is replacement
                function.backward = descriptor
    replacement_binding = MethodType(leased,weights.backend)
    weights.backend.binding = replacement_binding
    try:
        yield row
        expected = 120*(plan['operation']['actual_tokens'][rank]//1024) if rank in (2,3,4) else 0
        assert row['eligible_calls'] == expected
        assert row['native_warm_calls_checked'] == (expected if index == 0 else 0)
        assert weights.backend.binding is replacement_binding
        weights.backend.binding = original_binding
        row['closed'] = True
    finally:row['failed'] = not row['closed']
