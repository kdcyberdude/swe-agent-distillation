"""Pair4090 MLP backward rows; keep all physical forward GEMMs at1024.

Existing tail calls and5090 execution stay native. Original gate/up sibling
reuse is nested for paired tiles, with a bounded88MiB unused sibling. Both
forward and backward are checked against original1024 calls during warmup.
"""
from contextlib import contextmanager
import inspect
from types import FunctionType,MethodType

try:
    from . import large_sft_group1_run as group1
    from . import large_sft_mlp_lt as guarded
except ImportError:
    import large_sft_group1_run as group1
    import large_sft_mlp_lt as guarded

REPORTS = []
FAILED = []


@contextmanager
def physical_forward(torch,marlin):
    original_apply,original_op = marlin.apply_gptq_marlin_linear,marlin.ops.marlin_gemm
    destination = [None]
    stats = dict(paired_logical_calls=0,original1024_physical_calls=0,restored=False)
    def op(*args,**kwargs):
        if destination[0] is None:return original_op(*args,**kwargs)
        assert args[1] is None and kwargs['size_m'] == 1024
        assert tuple(destination[0].shape) == (1024,kwargs['size_n'])
        return original_op(args[0],destination[0],*args[2:],**kwargs)
    def apply(*args,**kwargs):
        inputs = args[0]
        if inputs.shape[-2] != 2048:return original_apply(*args,**kwargs)
        assert destination[0] is None and inputs.shape[0] == 1
        width = kwargs['output_size_per_partition']
        output = torch.empty((1,2048,width),device=inputs.device,dtype=inputs.dtype)
        try:
            for index,part in enumerate(inputs.split(1024,dim=-2)):
                destination[0] = output[0,index*1024:(index+1)*1024]
                selected = [part,*args[1:]]
                if index:selected[4] = marlin.marlin_make_workspace_new(inputs.device)
                value = original_apply(*selected,**kwargs)
                assert value.data_ptr() == destination[0].data_ptr(), 'Native GEMM ignored owned output slice'
                stats['original1024_physical_calls'] += 1
            stats['paired_logical_calls'] += 1
            return output
        finally:destination[0] = None
    marlin.apply_gptq_marlin_linear,marlin.ops.marlin_gemm = apply,op
    try:yield stats
    finally:
        assert marlin.apply_gptq_marlin_linear is apply and marlin.ops.marlin_gemm is op
        marlin.apply_gptq_marlin_linear,marlin.ops.marlin_gemm = original_apply,original_op
        stats['restored'] = True


def reuse_helper():
    module = group1.base.load(group1.base.RESEARCH/
        'sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py','paired_MLP_original_reuse')
    original = inspect.getsource(module.sibling_output_reuse.__wrapped__)
    before = '            and 0<inputs.shape[-2]<=1024)'
    after = '            and 0<inputs.shape[-2]<=2048)'
    assert original.count(before) == 1
    changed = original.replace(before,after)
    assert changed.replace(after,before) == original
    namespace = {**vars(module),'CAP':2*module.CAP}
    exec(compile(changed,__file__+':reuse_capacity_inverse','exec'),namespace)
    return namespace['sibling_output_reuse']


def forward(torch,module,inputs,original,begin,end,stats,warm):
    pieces = []
    full = inputs.shape[-2]//2048*2048
    gate,up = (value._actor_native_marlin_spec for value in (module.gate_proj,module.up_proj))
    assert gate['group_stems'] == up['group_stems'] and gate['group_shape'] == up['group_shape'] == (43008,5376)
    for part in inputs[:,:full].split(2048,dim=-2):
        begin(dict(path=gate['path'],stems=list(gate['group_stems'])),part)
        try:
            gate_value,up_value = module.gate_proj(part),module.up_proj(part)
            if torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                intermediate = checkpoint(lambda g,u:module.act_fn(g)*u,gate_value,up_value,
                    use_reentrant=False,preserve_rng_state=False)
            else:intermediate = module.act_fn(gate_value)*up_value
        except BaseException:
            end(interrupted=True)
            raise
        else:end()
        value = module.down_proj(intermediate)
        if warm:
            with torch.no_grad():expected = original(part)
            assert torch.equal(value.view(torch.int16),expected.view(torch.int16)), 'Warm paired MLP forward bytes differ'
            stats['warm_forward_calls_checked'] += 1
            stats['warm_forward_elements_checked'] += value.numel()
        stats['paired_forward_calls'] += 1
        pieces.append(value)
    for start in range(full,inputs.shape[-2],1024):pieces.append(original(inputs[:,start:start+1024]))
    return torch.cat(pieces,dim=-2)


@contextmanager
def binding(policy,torch,weights,plan):
    rank = weights.backend.owner.device.index
    index = len(REPORTS)
    stats = dict(rank=rank,objective=index,paired_forward_calls=0,warm_forward_calls_checked=0,
        warm_forward_elements_checked=0,paired_VJP_calls=0,warm_VJP_calls_checked=0,
        warm_VJP_elements_checked=0,activation_product_checkpoint=True,closed=False,failed=False)
    REPORTS.append(stats)
    if rank not in (2,3,4):
        yield stats
        stats['closed'] = True
        return
    assert index < 3
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    native = weights.backend.owner.native
    function = inspect.getclosurevars(policy.text_model.layers[-1].mlp.down_proj.forward).nonlocals['function']
    original_binding = weights.backend.binding
    restores = []
    def gemm(ctx,gradient,weight):
        incoming = gradient.reshape(-1,weight.shape[0])
        result = incoming.matmul(weight)
        if incoming.shape[0] == 2048 and '.mlp.' in ctx.spec['stem']:
            assert ctx.spec['stem'].split('.')[-1] in ('gate_proj','up_proj','down_proj')
            stats['paired_VJP_calls'] += 1
            if index == 0:
                expected = torch.cat([part.matmul(weight) for part in incoming.split(1024)],dim=0)
                assert torch.equal(result.view(torch.int16),expected.view(torch.int16)), 'Warm paired MLP VJP bytes differ'
                stats['warm_VJP_calls_checked'] += 1
                stats['warm_VJP_elements_checked'] += result.numel()
        return result
    @contextmanager
    def leased(_backend,selected,current_weights):
        assert selected is function and current_weights is weights
        with original_binding(selected,current_weights) as original_stats:
            descriptor = function.__dict__['backward']
            original = descriptor.__func__
            backward = inspect.getclosurevars(original).nonlocals['backward']
            assert isinstance(backward,staticmethod)
            changed = guarded.specialize(backward.__func__,gemm)
            replacement = staticmethod(guarded.closure_replace(original,'backward',staticmethod(changed)))
            function.backward = replacement
            try:yield original_stats
            finally:
                assert function.__dict__['backward'] is replacement
                function.backward = descriptor
    replacement_binding = MethodType(leased,weights.backend)
    weights.backend.binding = replacement_binding
    try:
        with reuse_helper()(native,True) as (reuse,begin,end),physical_forward(torch,marlin) as physical:
            stats['sibling_reuse'],stats['physical_forward'] = reuse,physical
            for layer in policy.text_model.layers:
                module = layer.mlp
                assert all(not p.requires_grad for p in module.parameters())
                original = module.forward
                def paired(_module,inputs,_original=original):
                    return forward(torch,_module,inputs,_original,begin,end,stats,index == 0)
                replacement = MethodType(paired,module)
                module.forward = replacement
                restores.append((module,original,replacement))
            yield stats
        count = plan['operation']['actual_tokens'][rank]//2048
        assert stats['paired_forward_calls'] == 120*count
        assert stats['paired_VJP_calls'] == 180*count
        assert stats['warm_forward_calls_checked'] == (120*count if index == 0 else 0)
        assert stats['warm_VJP_calls_checked'] == (180*count if index == 0 else 0)
        stats['closed'] = True
    except BaseException:
        stats['failed'] = True
        FAILED.append((weights,restores))
        raise
    finally:
        for module,original,replacement in reversed(restores):
            assert module.forward is replacement
            module.forward = original
        assert weights.backend.binding is replacement_binding
        weights.backend.binding = original_binding
