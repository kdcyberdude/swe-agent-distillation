"""Exact-root/native-gradient stage gate for one-layer host lookahead.

Keep the original prepared-only stage, two full six-document passes, quota,
native independent gradient controls and debug root hashes. No timing credit.
"""
from pathlib import Path

try:
    from . import large_sft_marlin_resident_stage as parent
    from . import large_sft_host_field_lookahead as lookahead
    from . import large_sft_marlin_resource_prepare as checkpoint
except ImportError:
    import large_sft_marlin_resident_stage as parent
    import large_sft_host_field_lookahead as lookahead
    import large_sft_marlin_resource_prepare as checkpoint

base=parent.worker.base


def validate_settings(plan):
    reference=plan['host_field_control_plan'];assert base.sha(reference['path'])==reference['sha256']
    previous=base.read(reference['path'])
    changed={'schema','job_label','plan_path','queue_directory','artifact_directory','source_sha256','scope','decision',
        'checkpoint_identity','host_field_control_plan'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==value for k,value in previous.items() if k not in changed),'Only host-field lookahead is admitted'
    assert plan['checkpoint_identity']==checkpoint.identity(previous['checkpoint_identity'])
    assert plan['physical_gpu']==3 and plan['selected_layer_indices']==list(range(21,29))
    assert Path(plan['artifact_directory']).name==plan['job_label']
    assert Path(plan['queue_directory']).name==plan['job_label']
    parent.validate_settings(plan)
    return plan


def source():
    original=parent.source()
    changes=[('    binding={}\n','    binding={}\n    lookahead={}\n'),
        ('        with anchors.binding(debug=True) as binding:worker.run(plan,args.output)',
         "        with anchors.binding(debug=True) as binding:\n"
         "            with _lookahead_binding(rank=plan['physical_gpu']) as lookahead:\n"
         "                worker.run(plan,args.output)"),
        ('        _failure(torch,args.output,binding,error)\n',
         "        _failure(torch,args.output,binding,error)\n"
         "        _write(args.output/'host-lookahead-failure.json',lookahead)\n"),
        ("    report.update(schema='large_sft_root_anchor_stage_debug_v2',root_anchor_binding=binding,root_anchor_gradient_checks=checks,",
         "    assert lookahead['restored'] and not lookahead['failed'] and lookahead['enabled']\n"
         "    assert sum(row['calls'] for row in lookahead['contexts'])==_root_checks(plan)\n"
         "    assert sum(row['prefetched_fields'] for row in lookahead['contexts'])>0\n"
         "    assert all(row['indices']==plan['selected_layer_indices'] for row in lookahead['contexts'])\n"
         "    report['host_field_lookahead']=lookahead\n"
         "    report.update(schema='large_sft_host_field_stage_debug_v1',root_anchor_binding=binding,root_anchor_gradient_checks=checks,")]
    changed=original
    for before,after in changes:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,'validate_settings':validate_settings,
    '_lookahead_binding':lookahead.binding,'_write':base.write}
exec(compile(source(),__file__+':same_stage_controls_and_original_caps_host_field_lookahead','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
