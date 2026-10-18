"""Exact-root/native-gradient stage gate for restored native caches and weights.

Use the already qualified copy-stream root policy, strict original quotas and
independent same-range native controls. No ANS fields, model or MFU credit.
"""
try:
    from . import large_sft_root_anchor_additional_stages as parent
    from . import large_sft_marlin_resident_stage_worker as worker
    from . import large_sft_shift20_partial_stage as quota
except ImportError:
    import large_sft_root_anchor_additional_stages as parent
    import large_sft_marlin_resident_stage_worker as worker
    import large_sft_shift20_partial_stage as quota


def validate_settings(plan):
    worker.validate_plan(plan)
    assert plan['root_hash_debug'] is True and plan['root_anchor_stride']==3 and plan['connections']==8
    assert plan['root_anchor_allocation_stream']=='copy' and plan['ANS_Torch_quota_rounding_margin_bytes']==32*2**20
    control=quota.reference(plan['root_anchor_gradient_control'])
    assert control['complete'] and control['passed'] and control['shifted_local_layer20_native_control']
    assert control['physical_gpu']==plan['physical_gpu'] and control['selected_layers']==plan['selected_layer_indices']
    assert control['GPU_MLP']==worker.NATIVE[plan['physical_gpu']]
    return plan


def source():
    original=parent.source()
    seams=[
        ('import large_sft_cached_stage_memory_probe as worker','import large_sft_marlin_resident_stage_worker as worker'),
        ('    worker.validate_plan(plan)\n','    worker.validate_plan(plan)\n    worker=_guarded_worker(torch,worker,plan)\n'),
        ("previous['selected_layers']==report['selected_layers'] and previous['GPU_MLP']==report['GPU_MLP']",
         "previous['selected_layers']==report['selected_layers']\n    assert previous['GPU_MLP']==_NATIVE[plan['physical_gpu']] and report['GPU_MLP']==_FULL[plan['physical_gpu']]")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,'validate_settings':validate_settings,
    '_guarded_worker':quota.guarded_worker,'_NATIVE':worker.NATIVE,'_FULL':worker.FULL}
exec(compile(source(),__file__+':same_native_roots_gradients_and_original_quota_prepared_only_owner','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
