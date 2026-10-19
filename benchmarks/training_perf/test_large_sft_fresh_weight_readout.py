from copy import deepcopy

import pytest

from benchmarks.training_perf import large_sft_fresh_weight_readout as audit


def fixture():
    rows=[]
    for gpu in (3,0):
        for label in audit.LABELS:
            sizes=[256,128,128] if label==audit.LABELS[1] else [512];offset=0;checks=[]
            for size in sizes:
                checks.append(dict(offset=offset,rows=size,all_BF16_words_exact=True,words=size*128));offset+=size
            rows.append(dict(physical_gpu=gpu,label=label,shape=[512,128],checks=checks,native_CUDA_repack=True,
                peak_Torch_reserved_bytes=1024,decode_seconds=dict(original_raw_decode=2.,existing_Marlin_decode=1.) if label.startswith('checkpoint.') else None))
    plan=dict(checkpoint_identity='checkpoint',GPU_cap_bytes=2**30,maximum_decode_to_raw_cost_ratio=1.)
    report=dict(complete=True,passed=True,updates=0,all_native_repack_and_decoded_BF16_word_checks_passed=True,
        all65536_scale_words_exact_on_both_architectures=True,all_grouped_QKV_offsets_and_repeated_KV_exact=True,
        arithmetic_changed=False,owner_or_raw_residency_changed=False,GPU_stage_or_model_admitted=False,
        model_integration_admitted=False,actual_SFT_FLOPs_credited=0,MFU_qualified=False,checkpoint_identity='checkpoint',records=rows)
    return report,plan


def test_exact_word_evidence_and_cost_gate_are_separate():
    report,plan=fixture();assert all(row['passed'] for row in audit.records(report,plan))
    report['records'][2]['decode_seconds']['existing_Marlin_decode']=3.
    assert not audit.records(report,plan)[0]['passed']


def test_missing_repeated_offset_and_nonfinite_timing_reject():
    report,plan=fixture()
    for change in ('missing','offset','finite','words'):
        value=deepcopy(report)
        if change=='missing':value['records'].pop()
        if change=='offset':value['records'][1]['checks'][2]['offset']=256
        if change=='finite':value['records'][2]['decode_seconds']['existing_Marlin_decode']=float('nan')
        if change=='words':value['records'][0]['checks'][0]['words']-=1
        with pytest.raises(AssertionError):audit.records(value,plan)
