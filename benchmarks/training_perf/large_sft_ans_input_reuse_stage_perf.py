"""Unhashed same-cap cost screen after its own reused-input stage proof."""
import json
from pathlib import Path

try:
    from . import large_sft_ans_quota_margin_stage_perf as parent
    from . import large_sft_ans_input_reuse_stage_probe as stage
except ImportError:
    import large_sft_ans_quota_margin_stage_perf as parent
    import large_sft_ans_input_reuse_stage_probe as stage


def validate_settings(plan):
    parent.parent.performance.validate_settings(plan)
    assert plan['ANS_Torch_quota_rounding_margin_bytes']==stage.parent.MARGIN
    assert plan['ANS_gate_up_raw_down_stage_proof'] is True and plan['ANS_direct_gate_up_stage_proof'] is True
    assert plan['ANS_reused_input_stage_proof'] is True
    assert plan['ANS_stage_GPU_MLP']==[24,25,26,27,28] and plan['root_anchor_allocation_stream']=='copy'
    proof=json.loads(Path(plan['root_anchor_debug_admission']['path']).read_text())
    assert proof['admitted_for_reused_input_unhashed_screen'] and proof['all_raw_down_fields_copied_once']
    assert proof['all1920encoded_record_births_and_retirements_conserved'] and proof['decoded_fields_exact']==3840
    stage.operation(plan['ANS_reused_input_operation'])
    margin=proof['Torch_quota_rounding_margin']
    assert margin['source_restored'] and margin['margin_bytes']==stage.parent.MARGIN and len(margin['calls'])==1
    call=margin['calls'][0]
    assert call['lowered_requested_bytes']==call['original_requested_bytes']-stage.parent.MARGIN
    stage.validate_backend(dict(ANS_source_binding_restored=True,gate_up_backend_and_host_layout_restored=True,
        direct_gate_up_backend_source_restored=True,input_reuse_backend_source_restored=True,ANS_field_records=proof['ANS_native_backend']))
    return plan


def source():
    original=parent.source()
    before='import large_sft_ans_gate_up_direct_root_cache as anchors'
    after='import large_sft_ans_input_reuse_root_cache as anchors'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':stage.validate_backend}
exec(compile(source(),__file__+':same_guarded_unhashed_stage_reused_input_storage','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
