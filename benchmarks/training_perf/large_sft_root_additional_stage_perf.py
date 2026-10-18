"""Unhashed absolute cost/fit screen after each stage's own native proof.

Keep the native codec, selected layers/cache and original per-stage cap.
Packet spans are headless/transportless proxy costs, not useful SFT MFU.
"""
import hashlib
import json
from pathlib import Path

try:
    from . import large_sft_root_anchor_additional_stages as parent
    from . import large_sft_root_anchor_stage_perf as profile
except ImportError:
    import large_sft_root_anchor_additional_stages as parent
    import large_sft_root_anchor_stage_perf as profile


def validate_settings(plan):
    assert plan['root_hash_debug'] is False
    parent.validate_settings({**plan,'root_hash_debug':True})
    reference=plan['root_anchor_debug_admission'];path=Path(reference['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==reference['sha256']
    proof=json.loads(path.read_text())
    assert proof['physical_gpu']==plan['physical_gpu'] and proof['selected_layers']==plan['selected_layer_indices'],'Debug proof belongs to another stage'
    assert proof['admitted_for_unhashed_stage_screen'] and not proof['full_model_memory_admitted']
    assert proof['actual_forward_root_hashes_exact']==parent.root_checks(plan)
    assert proof['per_document_BF16_gradient_tensors_exact']==12*sum(2 if i%6==5 else 4 for i in plan['selected_layer_indices'])
    assert proof['original_combined_GPU_cap_bytes']==plan['GPU_cap_bytes']
    return plan


def source():
    original=parent.source()
    seams=[
        ('        with anchors.binding(debug=True) as binding:worker.run(plan,args.output)',
         '        with _packet_profile(torch,worker.parent.parent.mixed.Stage,worker.parent.memory) as samples:\n'
         '            with anchors.binding(debug=False) as binding:worker.run(plan,args.output)'),
        ("sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)","sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0"),
        ("    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']",
         "    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']\n"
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


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_packet_profile':profile.packet_profile,'_profiles':profile.profiles}
exec(compile(source(),__file__+':same_native_stage_without_hash_copies','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
