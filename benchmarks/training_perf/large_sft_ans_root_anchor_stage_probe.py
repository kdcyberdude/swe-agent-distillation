"""Exact-root/gradient/allocator proof with ANS GPU fields and the same27 cache.

This debug run does no model updates and earns no useful SFT FLOPs. Source
replacement is invertible; the original stage and comparison gates remain.
"""
try:
    from . import large_sft_root_anchor_copy_stream_probe as parent
except ImportError:
    import large_sft_root_anchor_copy_stream_probe as parent


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['ANS_root_anchor_stage_proof'] is True
    return plan


def validate_backend(proof):
    assert proof['ANS_source_binding_restored']
    row=proof['ANS_field_records']
    assert row['encoded_records']==1536 and row['decoded_fields']==4608
    assert row['maximum_pending_owners']<=2 and row['all_owners_closed']
    assert row['native_device_allocator']['allocation_calls']>0
    assert row['native_device_allocator']['restored'] and row['native_device_allocator']['live_requested_bytes']==0


def source():
    original=parent.source()
    seams=[('import large_sft_root_anchor_copy_stream_cache as anchors','import large_sft_ans_root_anchor_cache as anchors'),
        ('with anchors.binding(debug=True) as binding:worker.run(plan,args.output)',
         'with anchors.binding(plan,debug=True) as binding:worker.run(plan,args.output)'),
        ("    assert binding['restored'] and sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456",
         "    _validate_backend(binding)\n    assert binding['restored'] and sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':validate_backend}
exec(compile(source(),__file__+':same_stage_ANS_fields','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
