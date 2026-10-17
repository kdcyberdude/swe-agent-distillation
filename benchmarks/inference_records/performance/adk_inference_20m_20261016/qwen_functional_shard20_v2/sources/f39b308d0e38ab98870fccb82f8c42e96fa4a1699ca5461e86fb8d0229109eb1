import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import inference_qwen_functional_follow as follow


def records():
    paired=dict(shard=3,shard_complete=True,shard_paired_no_regression=True,native_correct_candidate_incorrect=[],
        paired_examples=98,exact_token_pairs=98,native_BF16_identical=True,actual_input_audited_states=1)
    numerical=dict(shard=3,completed=True,actual_active_bindings=1,actual_inputs=[dict(native_BF16_bits_equal=True,
        original_checkpoint_weight_and_scale_hash_match=True,CPU_F64_relative_l2=.001,
        CPU_F64_max_error_over_reference_rms=.004,GPU_F64_reference_max_absolute_error=0.)])
    return paired,numerical


def test_incomplete_pairs_losses_missing_audits_and_numerical_failures_block_admission():
    a,b=records();follow.require_passed(a,b,3)
    for change in ('incomplete','loss','tokens','missing','weight','BF16','F64','shard'):
        p,n=copy.deepcopy((a,b))
        if change=='incomplete':p['shard_complete']=False
        elif change=='loss':p['native_correct_candidate_incorrect']=[[42,'gsm8k',3]]
        elif change=='tokens':p['exact_token_pairs']-=1
        elif change=='missing':n['actual_inputs']=[]
        elif change=='weight':n['actual_inputs'][0]['original_checkpoint_weight_and_scale_hash_match']=False
        elif change=='BF16':n['actual_inputs'][0]['native_BF16_bits_equal']=False
        elif change=='F64':n['actual_inputs'][0]['CPU_F64_relative_l2']=.011
        else:n['shard']=4
        with pytest.raises(ValueError):follow.require_passed(p,n,3)
    # Additional active shapes must be independently audited, rather than capped at96.
    a['actual_input_audited_states']=b['actual_active_bindings']=2;b['actual_inputs']*=2
    follow.require_passed(a,b,3)


def test_reused_audit_requires_unchanged_input_bytes(tmp_path):
    original=tmp_path/'original';original.write_text('closed input')
    record=tmp_path/'audit.json';record.write_text(json.dumps(dict(source_sha256={str(original):follow.sha(original)})))
    follow.checked_record(record);original.write_text('changed input')
    with pytest.raises(ValueError):follow.checked_record(record)
    record.write_text('{}')
    with pytest.raises(ValueError):follow.checked_record(record)


def test_successor_preserves_generator_and_excludes_gpus_from_cpu_job(tmp_path):
    source=tmp_path/'spec.json';source.write_text('{}');proof=tmp_path/'audit.json';proof.write_text('{}')
    settings=dict(self_spec=str(source),controller_sources_sha256={str(Path(follow.__file__).resolve()):follow.sha(Path(follow.__file__))})
    base=dict(label='previous',command=['python','original.py','--shard','3','--spec','unchanged.json'],
        source_sha256={},gpus=list(range(6)),cpu_threads=22,max_ram_gib=195,timeout_seconds=7200)
    before=copy.deepcopy(base);generation,cpu=follow.successors(settings,base,3,[proof])
    assert base==before and generation['command']==['python','original.py','--shard','4','--spec','unchanged.json']
    assert generation['gpus']==list(range(6)) and generation['timeout_seconds']==7200
    assert cpu['gpus']==[] and cpu['cpu_threads']==2 and cpu['max_ram_gib']==12
    assert cpu['source_sha256']==generation['source_sha256'] and cpu['command'][cpu['command'].index('--shard')+1]=='4'


def test_paired_loss_never_calls_tensor_auditor_or_enqueues(tmp_path,monkeypatch):
    quality=tmp_path/'quality.json';quality.write_text(json.dumps(dict(shards=32)))
    queue=tmp_path/'queue';job=queue/'jobs/adk-qwen-32k-mirage-functional-shard03-native030-20261016-v2';job.mkdir(parents=True)
    (job/'receipt.json').write_text(json.dumps(dict(exit_code=0,timed_out=False)))
    (job/'job.json').write_text(json.dumps(dict(source_sha256={})))
    records_dir=tmp_path/'records';(records_dir/'preparation').mkdir(parents=True)
    paired,numerical=records();paired['native_correct_candidate_incorrect']=[[42,'gsm8k',3]]
    settings=dict(controller_sources_sha256={},quality_spec=str(quality),quality_spec_sha256=follow.sha(quality),
        queue=str(queue),records=str(records_dir),paired_auditor='paired',input_auditor='numerical')
    calls=[]
    def module(name):
        calls.append(name)
        if name!='paired':raise AssertionError('Failed pair reached another stage')
        return dict(audit=lambda *args:paired)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');monkeypatch.setattr(follow,'full_contract',lambda _:None)
    monkeypatch.setattr(follow.runpy,'run_path',module)
    monkeypatch.setattr(follow,'ordered_enqueue',lambda *args:pytest.fail('Admitted work after quality loss'))
    with pytest.raises(ValueError):follow.run(SimpleNamespace(output=tmp_path/'output',shard=3),settings)
    assert calls==['paired']
