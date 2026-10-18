"""Preserve the closed backend proof before validating its Python shape.

Ledger.report returns stream tuples in memory and lists after JSON. Normalize
only that representation and keep every original device/stream/count guard.
Tensor operations and cache/root/quota policies are inherited unchanged.
"""
try:
    from . import large_sft_shift20_partial_stage as parent
except ImportError:
    import large_sft_shift20_partial_stage as parent


def validate_backend(proof,plan):
    row=proof['ANS_field_records'];allocator=row['native_device_allocator']
    normalized={**proof,'ANS_field_records':{**row,'native_device_allocator':{**allocator,
        'device_streams':[list(pair) for pair in allocator['device_streams']]}}}
    parent.validate_backend(normalized,plan)


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['shift20_partial_metadata_v2'] is True
    return plan


def source():
    original=parent.source()
    before="    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']"
    after=before+"\n    report.update(root_anchor_binding=binding,root_anchor_gradient_control=plan['root_anchor_gradient_control'],\n        backend_metadata_preserved_before_validation=True)\n    worker.base.write(args.output/'result.json',report)"
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':validate_backend}
exec(compile(source(),__file__+':same_tensor_ops_preserved_and_normalized_metadata','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
