"""Same-cap stage proof: five gate/up GPU caches and raw down host fields.

This changes field placement after the full fifth MLP cache failed to fit.
No model arithmetic, masks, useful work or training quality is changed or
qualified by this proxy stage proof.
"""
try:
    from . import large_sft_ans_root_fifth_layer_probe as parent
except ImportError:
    import large_sft_ans_root_fifth_layer_probe as parent


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['ANS_gate_up_raw_down_stage_proof'] is True
    return plan


def validate_backend(proof):
    assert proof['ANS_source_binding_restored'] and proof['gate_up_backend_and_host_layout_restored']
    row=proof['ANS_field_records']
    assert row['encoded_records']==1920 and row['decoded_fields']==3840
    assert row['retained_GPU_fields']==['gate','up'] and row['raw_host_field']=='down'
    assert row['discarded_encoded_down_bytes']>0 and row['transient_three_field_encoder']
    assert row['maximum_pending_owners']<=2 and row['all_owners_closed']
    allocator=row['native_device_allocator']
    assert allocator['allocation_calls']>0 and allocator['restored'] and allocator['live_requested_bytes']==0


def source():
    original=parent.source()
    before='import large_sft_ans_root_anchor_cache as anchors'
    after='import large_sft_ans_gate_up_root_cache as anchors'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':validate_backend}
exec(compile(source(),__file__+':same_fifth_stage_gate_up_and_host_down','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
