"""Read-only capture of actual frozen-linear incoming and returned gradients.

Tap the existing OwnerFixedBase backward, after its original leased operation.
Only rank2/layers58-59, first1024 rows per stem/objective, at most three
objectives and2GiB retained tensor data. Returned tensor objects are unchanged.
"""
from contextlib import contextmanager
import inspect

try:
    from . import large_sft_run as base
except ImportError:
    import large_sft_run as base


@contextmanager
def binding(policy,torch,weights,output,rank,*,objective_index,enabled=False):
    assert enabled is True
    stats = dict(restored=False,captures=0,tensor_bytes=0,arithmetic_changed=False)
    if rank != 2:
        try:yield stats
        finally:stats['restored'] = True
        return
    module = policy.text_model.layers[-1].mlp.down_proj
    function = inspect.getclosurevars(module.forward).nonlocals['function']
    assert function.__name__ == 'OwnerFixedBase'
    assert inspect.getclosurevars(function.forward).nonlocals['owner'] is weights.backend.owner
    owner = weights.backend.owner
    original = function.__dict__['backward']
    assert isinstance(original,staticmethod)
    seen = set()
    def backward(ctx,incoming):
        # The surrounding transport admits only this exact owner's closure.
        assert owner is weights.backend.owner
        result = original.__func__(ctx,incoming)
        spec = ctx.spec
        cycle = objective_index
        key = (cycle,spec['layer'],spec['stem'])
        if spec['layer'] in (58,59) and 0 <= cycle <= 2 and key not in seen:
            from safetensors.torch import save_file
            matrix = incoming.detach().reshape(-1,incoming.shape[-1])
            gradient = result[0].detach().reshape(-1,result[0].shape[-1])
            count = min(1024,matrix.shape[0])
            tensors = dict(incoming=matrix[:count].cpu().contiguous(),
                           native_gradient=gradient[:count].cpu().contiguous())
            size = sum(x.numel()*x.element_size() for x in tensors.values())
            assert stats['tensor_bytes']+size <= 2*2**30
            directory = output/'linear-vjp-captures'
            directory.mkdir(exist_ok=True)
            path = directory/(f'rank{rank}.cycle{cycle}.layer{spec["layer"]}.'+spec['stem'].split('.')[-1]+'.safetensors')
            assert not path.exists()
            save_file(tensors,str(path))
            base.write(path.with_suffix('.json'),dict(path=str(path),sha256=base.sha(path),
                rank=rank,cycle=cycle,cycle0='warmup; cycle1/2 genuine reset-warmup training updates',
                spec=spec,owner_generation=ctx.owner_generation,original_shape=list(incoming.shape),
                selected_rows=[0,count],weight_and_incoming_representation='original_BF16',
                original_leased_backward_result_unchanged=True,source_sha256=base.sha(__file__)))
            stats['tensor_bytes'] += size
            stats['captures'] += 1
            seen.add(key)
        return result
    replacement = staticmethod(backward)
    function.backward = replacement
    try:yield stats
    finally:
        if weights.failed:
            stats['failed_transport_binding_retained'] = True
        else:
            assert function.__dict__['backward'] is replacement
            function.backward = original
            stats['restored'] = True
