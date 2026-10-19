"""GPU4 global47 cache qualification against unchanged native stage gradients.

Two six-document proxy passes retain2688 actual-root byte checks, independent
per-document BF16 gradient controls, original22GiB cap and32MiB quota margin.
Prepared-only weights preserve the current decoder. No SFT work or MFU credit.
"""
from pathlib import Path

try:
    from . import large_sft_root_anchor_additional_stages as entry
    from . import large_sft_marlin_resident_stage_worker as resident
    from . import large_sft_cached_stage_memory_probe as cached
    from . import large_sft_global47_cache as placement
    from . import large_sft_shift20_partial_stage as quota
except ImportError:
    import large_sft_root_anchor_additional_stages as entry
    import large_sft_marlin_resident_stage_worker as resident
    import large_sft_cached_stage_memory_probe as cached
    import large_sft_global47_cache as placement
    import large_sft_shift20_partial_stage as quota

base=cached.base
stage=cached.parent


def validate_plan(plan):
    cached.validate_plan(plan)
    assert plan['physical_gpu']==4 and plan['selected_layer_indices']==list(range(41,48))
    assert plan['global47_cache_swap'] is True and plan['operation_GPU_MLP']==list(placement.AFTER)
    assert plan['GPU_cap_bytes']==22*2**30 and plan['passes']==2
    resident.resident.validate_operation(plan['marlin_native_decode_operation'])
    return plan


def validate_settings(plan):
    validate_plan(plan)
    assert plan['root_hash_debug'] is True and plan['root_anchor_stride']==3 and plan['connections']==8
    assert plan['root_anchor_allocation_stream']=='copy' and plan['ANS_Torch_quota_rounding_margin_bytes']==32*2**20
    control=quota.reference(plan['root_anchor_gradient_control'])
    assert control['complete'] and control['passed']
    assert control['physical_gpu']==4 and control['selected_layers']==plan['selected_layer_indices']
    assert control['GPU_MLP']==list(placement.BEFORE)
    receipt=base.read(Path(plan['root_anchor_gradient_control']['path']).parent.parent/'receipt.json')
    assert receipt['exit_code']==0 and not receipt['timed_out']
    return plan


def run(plan,output):
    import torch
    validate_plan(plan)
    before=stage.pipeline.GPU_MLP;after=placement.swap(before)
    proof=dict(before=list(before),during=list(after),restored=False)
    stage.pipeline.GPU_MLP=after
    try:
        with cached.cache.binding() as setup,stage.memory.Meter(torch).binding() as meter:
            resident._run(plan,output,'stage')
        result=base.read(output/'result.json')
        result.update(encoded_allocator_memory=meter.report(),immutable_setup_cache=setup,
            global47_cache_placement=proof,scope=__doc__)
        base.write(output/'result.json',result)
    finally:
        assert stage.pipeline.GPU_MLP is after
        stage.pipeline.GPU_MLP=before;proof['restored']=True
        path=output/'result.json'
        if path.exists():
            result=base.read(path);result['global47_cache_placement']=proof;base.write(path,result)


def source():
    return placement.replace(entry.source(),[
        ('import large_sft_cached_stage_memory_probe as worker','import large_sft_global47_stage as worker'),
        ('import large_sft_root_anchor_copy_stream_cache as anchors','import large_sft_global47_cache as anchors'),
        ('    worker.validate_plan(plan)\n','    worker.validate_plan(plan)\n    worker=_guarded_worker(torch,worker,plan)\n'),
        ("previous['selected_layers']==report['selected_layers'] and previous['GPU_MLP']==report['GPU_MLP']",
         "previous['selected_layers']==report['selected_layers']\n    assert previous['GPU_MLP']==[42,43,44,45,46] and report['GPU_MLP']==[42,43,44,45,47]"),
    ])


scope={**entry.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_guarded_worker':quota.guarded_worker}
exec(compile(source(),__file__+':same_roots_gradients_and_quota_global47','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
