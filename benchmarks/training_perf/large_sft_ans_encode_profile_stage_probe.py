"""Diagnostic host phases during the qualified same-cap unhashed stage.

Keep all original GPU operations and native gradients. Host-clock observations
are excluded from speed promotion and do not establish useful SFT MFU.
"""
import hashlib
import json
from pathlib import Path

try:
    from . import large_sft_ans_quota_margin_stage_perf as parent
except ImportError:
    import large_sft_ans_quota_margin_stage_perf as parent


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['ANS_encode_host_phase_profile_stage'] is True
    reference=plan['ANS_encode_host_phase_operation'];path=Path(reference['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==reference['sha256']
    proof=json.loads(path.read_text())
    assert proof['all8_input_and_packed_record_SHA_equal_to_unprofiled']
    assert proof['records_exact']==8 and proof['gate_up_field_reads_exact']==48 and proof['invalid_record_controls_rejected']==48
    assert proof['all_native_callback_bytes_released_and_restored']
    return plan


def validate_backend(proof):
    parent.stage.parent.validate_backend(proof)
    assert proof['encode_profile_backend_source_restored']
    row=proof['ANS_field_records']
    samples=row['encode_CPU_profile'];assert len(samples)==row['encoded_records']==1920
    assert row['encode_CPU_profile_maximum_records']==1920
    assert [s['record'] for s in samples]==list(range(1,1921))


def source():
    original=parent.source()
    before='import large_sft_ans_gate_up_direct_root_cache as anchors'
    after='import large_sft_ans_encode_profile_root_cache as anchors'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':validate_backend}
exec(compile(source(),__file__+':same_guarded_stage_host_clock_diagnostic','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
