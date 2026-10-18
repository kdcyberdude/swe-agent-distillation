"""Unhashed gate/up GPU and raw-down host stage screen after its exact proof."""
import json
from pathlib import Path

try:
    from . import large_sft_ans_root_anchor_stage_perf as parent
    from . import large_sft_ans_gate_up_stage_probe as stage
except ImportError:
    import large_sft_ans_root_anchor_stage_perf as parent
    import large_sft_ans_gate_up_stage_probe as stage


def validate_settings(plan):
    parent.performance.validate_settings(plan)
    assert plan['ANS_gate_up_raw_down_stage_proof'] is True
    assert plan['ANS_stage_GPU_MLP']==[24,25,26,27,28] and plan['root_anchor_allocation_stream']=='copy'
    proof=json.loads(Path(plan['root_anchor_debug_admission']['path']).read_text())
    assert proof['admitted_for_gate_up_raw_down_unhashed_screen'] and proof['all_raw_down_fields_copied_once']
    assert proof['all1920encoded_record_births_and_retirements_conserved'] and proof['decoded_fields_exact']==3840
    stage.validate_backend(dict(ANS_source_binding_restored=True,gate_up_backend_and_host_layout_restored=True,
        ANS_field_records=proof['ANS_native_backend']))
    return plan


def source():
    original=parent.source()
    seams=[('import large_sft_ans_root_anchor_cache as anchors','import large_sft_ans_gate_up_root_cache as anchors'),
        ('with anchors.binding(plan,debug=False) as binding:worker.run(plan,args.output)',
         'with _selection(worker), anchors.binding(plan,debug=False) as binding:worker.run(plan,args.output)'),
        ("    assert previous['selected_layers']==report['selected_layers'] and previous['GPU_MLP']==report['GPU_MLP']",
         "    assert previous['selected_layers']==report['selected_layers']\n"
         "    assert previous['GPU_MLP']==[25,26,27,28] and report['GPU_MLP']==[24,25,26,27,28]")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':stage.validate_backend,'_selection':stage.parent.selection}
exec(compile(source(),__file__+':same_five_gate_up_unhashed_stage','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
