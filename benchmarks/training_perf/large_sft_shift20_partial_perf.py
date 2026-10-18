"""Unhashed shifted partial-cache cost after recovered root/gradient checks.

Retain all native callback/device/stream, gradient, source and original-cap
guards. Failed debug jobs remain failed; this run preserves complete backend
metadata before validation. Headless stage spans do not establish useful MFU.
"""
try:
    from . import large_sft_shift20_partial_stage_v2 as parent
    from . import large_sft_root_anchor_stage_perf as profile
except ImportError:
    import large_sft_shift20_partial_stage_v2 as parent
    import large_sft_root_anchor_stage_perf as profile


def validate_recovery(proof,plan):
    assert proof['physical_gpu']==plan['physical_gpu'] and proof['selected_layers']==plan['selected_layer_indices'],'Recovery belongs to another stage'
    assert proof['GPU_MLP']==plan['partial_GPU_MLP']
    assert proof['admitted_for_metadata_preserving_unhashed_screen']
    assert proof['queue_job_successful'] is False and proof['terminal_exit_code_preserved']==1
    assert proof['actual_native_device_stream_values_unavailable'] and proof['successor_must_preserve_and_validate_complete_native_backend_metadata']
    assert proof['callback_counts_and_closure_assertions_passed_before_representation_failure']
    assert proof['actual_forward_root_hashes_exact']==384*len(plan['selected_layer_indices'])
    assert proof['per_document_BF16_gradient_tensors_exact']==12*sum(2 if i%6==5 else 4 for i in plan['selected_layer_indices'])
    assert proof['all_cumulative_context_reports_joined_to_original_frozen_recycle_policy'] and proof['all_host_fields_copied_once']
    assert proof['original_combined_GPU_cap_bytes']==plan['GPU_cap_bytes']
    assert proof['peak_Torch_reserved_plus_external_bytes']<=plan['GPU_cap_bytes']
    assert not proof['full_model_memory_admitted'] and not proof['MFU_qualified']


def validate_settings(plan):
    assert plan['root_hash_debug'] is False
    parent.validate_settings({**plan,'root_hash_debug':True})
    proof=parent.parent.reference(plan['root_anchor_debug_admission'])
    validate_recovery(proof,plan)
    for name in ('result','receipt','job'):parent.parent.reference(proof[name])
    return plan


def source():
    original=parent.source()
    seams=[
        ('        with anchors.binding(plan,debug=True) as binding:worker.run(plan,args.output)',
         '        with _packet_profile(torch,worker.stage.parent.mixed.Stage,worker.stage.memory) as samples:\n'
         '            with anchors.binding(plan,debug=False) as binding:worker.run(plan,args.output)'),
        ("sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)","sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0"),
        ('    _validate_backend(binding,plan)',"    report['root_anchor_packet_profile']=_profiles(samples)\n    _validate_backend(binding,plan)"),
        ("schema='large_sft_root_anchor_stage_debug_v2'","schema='large_sft_root_anchor_stage_perf_v1'"),
        ('debug_hashes_preclude_performance_claim=True','debug_hashes_preclude_performance_claim=False')]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_packet_profile':profile.packet_profile,'_profiles':profile.profiles}
exec(compile(source(),__file__+':same_shifted_partial_ops_without_debug_hashes','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
