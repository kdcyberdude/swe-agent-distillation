"""Unhashed original-cap stage cost after actual prepared-only owner proof."""
try:
    from . import large_sft_marlin_resident_stage as parent
    from . import large_sft_root_anchor_stage_perf as profile
except ImportError:
    import large_sft_marlin_resident_stage as parent
    import large_sft_root_anchor_stage_perf as profile


def validate_settings(plan):
    assert plan['root_hash_debug'] is False
    parent.validate_settings({**plan,'root_hash_debug':True})
    proof=parent.quota.reference(plan['root_anchor_debug_admission'])
    assert proof['physical_gpu']==plan['physical_gpu'] and proof['selected_layers']==plan['selected_layer_indices'],'Owner proof belongs to another stage'
    assert proof['GPU_MLP']==plan['native_full_GPU_MLP'] and proof['admitted_for_prepared_only_unhashed_stage']
    assert proof['actual_forward_root_hashes_exact']==384*len(plan['selected_layer_indices'])
    assert proof['per_document_BF16_gradient_tensors_exact']==12*sum(2 if i%6==5 else 4 for i in plan['selected_layer_indices'])
    assert proof['original_combined_GPU_cap_bytes']==plan['GPU_cap_bytes'] and not proof['full_model_memory_admitted']
    assert proof['native_decode_operation']==plan['marlin_native_decode_operation']
    owner=proof['prepared_only_weight_owner'];assert owner['closed'] and not owner['failed'] and owner['current_raw_bytes']==0 and owner['tables_retired']
    return plan


def source():
    original=parent.source()
    seams=[
        ('        with anchors.binding(debug=True) as binding:worker.run(plan,args.output)',
         '        with _packet_profile(torch,worker.stage.parent.mixed.Stage,worker.stage.memory) as samples:\n'
         '            with anchors.binding(debug=False) as binding:worker.run(plan,args.output)'),
        ("sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)","sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0"),
        ("    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']",
         "    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']\n"
         "    report['root_anchor_binding']=binding;worker.base.write(args.output/'result.json',report)\n"
         "    report['root_anchor_packet_profile']=_profiles(samples)"),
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


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,'validate_settings':validate_settings,
    '_packet_profile':profile.packet_profile,'_profiles':profile.profiles}
exec(compile(source(),__file__+':same_prepared_only_stage_without_hash_synchronization','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
