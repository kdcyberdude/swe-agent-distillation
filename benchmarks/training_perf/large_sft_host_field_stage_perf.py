"""Warm-stage cost screen after exact host-lookahead root/gradient proof.

Same original prepared stage, six documents, native controls and quota. Disable
debug hashes only after the successful actual-stage gate; no model/MFU claim.
"""
from pathlib import Path

try:
    from . import large_sft_host_field_stage as gate
    from . import large_sft_marlin_resident_stage_perf as parent
    from . import large_sft_root_anchor_stage_perf as profile
except ImportError:
    import large_sft_host_field_stage as gate
    import large_sft_marlin_resident_stage_perf as parent
    import large_sft_root_anchor_stage_perf as profile

base=gate.base


def validate_settings(plan):
    reference=plan['host_field_perf_control_plan'];assert base.sha(reference['path'])==reference['sha256']
    previous=base.read(reference['path'])
    changed={'schema','job_label','plan_path','queue_directory','artifact_directory','source_sha256','scope','decision',
        'checkpoint_identity','host_field_perf_control_plan','host_field_debug_admission'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in changed),'Unchanged native stage cost contract required'
    assert plan['checkpoint_identity']==gate.checkpoint.identity(previous['checkpoint_identity'])
    assert plan['physical_gpu']==3 and plan['selected_layer_indices']==list(range(21,29))
    assert Path(plan['artifact_directory']).name==Path(plan['queue_directory']).name==plan['job_label']
    parent.validate_settings(plan)
    proof=plan['host_field_debug_admission'];assert base.sha(proof['path'])==proof['sha256'];proof=base.read(proof['path'])
    assert proof['admitted_for_host_field_unhashed_stage'] and proof['actual_forward_root_hashes_exact']==3072
    assert proof['per_document_BF16_gradient_tensors_exact']==360 and not proof['full_model_memory_admitted']
    assert proof['selected_layers']==plan['selected_layer_indices'] and proof['GPU_MLP']==plan['native_full_GPU_MLP']
    assert proof['original_combined_GPU_cap_bytes']==plan['GPU_cap_bytes'] and proof['headroom_bytes']>0
    look=proof['host_field_lookahead'];assert look['enabled'] and look['restored'] and not look['failed']
    job=proof['job'];assert base.sha(job['path'])==job['sha256'];job=base.read(job['path'])
    for module in (gate.lookahead,gate):
        name=str(Path(module.__file__).resolve());assert base.sha(name)==job['source_sha256'][name]==plan['source_sha256'][name]
    return plan


def source():
    original=gate.source()
    before="        with anchors.binding(debug=True) as binding:\n            with _lookahead_binding(rank=plan['physical_gpu']) as lookahead:\n                worker.run(plan,args.output)"
    after="        with _packet_profile(torch,worker.stage.parent.mixed.Stage,worker.stage.memory) as samples:\n            with anchors.binding(debug=False) as binding:\n                with _lookahead_binding(rank=plan['physical_gpu']) as lookahead:\n                    worker.run(plan,args.output)"
    changes=[(before,after),
        ("sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)","sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0"),
        ("    report['host_field_lookahead']=lookahead", "    report['host_field_lookahead']=lookahead\n    report['root_anchor_packet_profile']=_profiles(samples)"),
        ("schema='large_sft_host_field_stage_debug_v1'","schema='large_sft_host_field_stage_perf_v1'"),
        ('debug_hashes_preclude_performance_claim=True','debug_hashes_preclude_performance_claim=False')]
    changed=original
    for before,after in changes:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**gate.main.__globals__,'__file__':__file__,'__doc__':__doc__,'validate_settings':validate_settings,
    '_packet_profile':profile.packet_profile,'_profiles':profile.profiles}
exec(compile(source(),__file__+':same_native_stage_with_host_lookahead_no_debug_hashes','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
