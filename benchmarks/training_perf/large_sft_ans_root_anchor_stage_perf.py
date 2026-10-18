"""Unhashed same27 ANS stage screen after its own exact debug admission.

Retain the original packet event spans, full gradient controls and allocator
caps. This measures proxy stage cost and does not qualify model useful MFU.
"""
import json
from pathlib import Path

try:
    from . import large_sft_ans_root_anchor_stage_probe as parent
    from . import large_sft_root_anchor_stage_perf as performance
except ImportError:
    import large_sft_ans_root_anchor_stage_probe as parent
    import large_sft_root_anchor_stage_perf as performance


def validate_settings(plan):
    performance.validate_settings(plan)
    assert plan['ANS_root_anchor_stage_proof'] is True and plan['root_anchor_allocation_stream']=='copy'
    proof=json.loads(Path(plan['root_anchor_debug_admission']['path']).read_text())
    assert proof['admitted_for_same27_unhashed_stage_screen']
    assert proof['all_encoded_births_and_retirements_conserved'] and proof['ANS_field_unpacks']==4608
    parent.validate_backend(dict(ANS_source_binding_restored=True,ANS_field_records=proof['ANS_native_backend']))
    return plan


def source():
    original=parent.source()
    seams=[
        ('        with anchors.binding(plan,debug=True) as binding:worker.run(plan,args.output)',
         '        with _packet_profile(torch,worker.parent.parent.mixed.Stage,worker.parent.memory) as samples:\n'
         '            with anchors.binding(plan,debug=False) as binding:worker.run(plan,args.output)'),
        ("sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456","sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0"),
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
    'validate_settings':validate_settings,'_packet_profile':performance.packet_profile,'_profiles':performance.profiles}
exec(compile(source(),__file__+':same_ANS_stage_without_root_hashes','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
