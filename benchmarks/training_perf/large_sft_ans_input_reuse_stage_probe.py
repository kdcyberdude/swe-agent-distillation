"""Fresh exact-root/gradient proof for persistent ANS input storage.

Retain the original22GiB combined guard and stricter32MiB quota margin.
Stable84MiB scratch may change fit; operation semantics alone do not admit it.
"""
import hashlib
import json
from pathlib import Path

try:
    from . import large_sft_ans_quota_margin_stage_probe as parent
except ImportError:
    import large_sft_ans_quota_margin_stage_probe as parent


def operation(reference):
    path=Path(reference['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==reference['sha256']
    proof=json.loads(path.read_text())
    assert proof['admitted_for_same_cap_reused_input_stage_debug']
    assert proof['records_exact']==8 and proof['gate_up_field_reads_exact']==48 and proof['invalid_record_controls_rejected']==48
    assert proof['all65536BF16words_exact_on_both_architectures']
    assert proof['all_native_callback_bytes_released_and_restored']
    assert proof['different_same_shape_inputs_and_retained_records_after_overwrites_exact']


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['ANS_reused_input_stage_proof'] is True
    operation(plan['ANS_reused_input_operation'])
    return plan


def validate_backend(proof):
    parent.parent.validate_backend(proof)
    assert proof['input_reuse_backend_source_restored']
    row=proof['ANS_field_records']
    assert row['input_batch_shapes']==[334,357,396,398,413,468,1024]
    assert row['input_batch_constructions']==7 and row['input_batch_reuses']==1913
    assert row['input_wire_capacity_bytes']==84*2**20
    assert row['input_batches_and_wire_released_before_codec_close']


def source():
    original=parent.source()
    before='import large_sft_ans_gate_up_direct_root_cache as anchors'
    after='import large_sft_ans_input_reuse_root_cache as anchors'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':validate_backend}
exec(compile(source(),__file__+':same_guarded_stage_reused_input_storage','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
