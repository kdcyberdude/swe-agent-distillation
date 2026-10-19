import inspect

import pytest

from benchmarks.training_perf import large_sft_marlin_weight_decode_probe_v4 as probe
from benchmarks.training_perf import large_sft_marlin_weight_decode_v4_readout as reader


def test_original_canary_words_and_bounds_survive_timing_only_change():
    changed=probe.source()
    for before,after in reversed(probe.SEAMS):changed=changed.replace(after,before,1)
    assert changed==inspect.getsource(probe.parent.main)
    assert probe.main.__globals__['current'] is probe.candidate.parent
    compile(probe.source(),'three_cost_canary','exec')


def test_original_record_audit_retains_every_semantic_gate():
    changed=reader.source()
    for before,after in reversed(reader.SEAMS):changed=changed.replace(after,before,1)
    assert changed==inspect.getsource(reader.parent.records)
    plan=dict(checkpoint_identity={'control':True},GPU_cap_bytes=2**30,maximum_decode_to_current_cost_ratio=.95)
    report=dict(complete=True,passed=True,updates=0,all_native_repack_and_decoded_BF16_word_checks_passed=True,
        all65536_scale_words_exact_on_both_architectures=True,all_grouped_QKV_offsets_and_repeated_KV_exact=True,
        arithmetic_changed=False,owner_or_raw_residency_changed=False,GPU_stage_or_model_admitted=False,
        model_integration_admitted=False,actual_SFT_FLOPs_credited=0,MFU_qualified=False,
        checkpoint_identity=plan['checkpoint_identity'],records=[])
    for gpu in (3,0):
        for label in reader.parent.LABELS:
            groups=[256,128,128] if label==reader.parent.LABELS[1] else [512];offset=0;checks=[]
            for rows in groups:
                checks.append(dict(offset=offset,rows=rows,all_BF16_words_exact=True,words=rows*128));offset+=rows
            report['records'].append(dict(physical_gpu=gpu,label=label,native_CUDA_repack=True,
                peak_Torch_reserved_bytes=2**29,shape=[512,128],checks=checks,
                decode_seconds=dict(original_raw_decode=.1,current_v3_decode=1.,candidate_v4_decode=.95) if label.startswith('checkpoint.') else None))
    assert all(row['passed'] for row in reader.records(report,plan))
    report['records'][-1]['decode_seconds']['candidate_v4_decode']=.951
    assert not reader.records(report,plan)[-1]['passed']
    report['records'][-1]['decode_seconds']['candidate_v4_decode']=float('nan')
    with pytest.raises(AssertionError):reader.records(report,plan)
