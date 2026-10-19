from copy import deepcopy
import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_six_document_KV_probe as m


def fixture(tmp_path):
    def reference(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value))
        return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rows=[]
    for gpu in range(6):
        rows.append(dict(physical_gpu=gpu,page_mapping={str(doc):list(range(16)) for doc in range(6)},
            peak_live_KV_pages=16,operation_sequence=[['F',doc,0,1024] for doc in range(6)]))
    admission=reference('admission.json',dict(admitted=True,both_architectures_global59_Y_gX_LoRA_alias_lifetimes_passed=True))
    planning=reference('planning.json',dict(records=[dict(repetition=1,variant='last_stage_natural_cap',stages=rows)]))
    source=tmp_path/'source.py';source.write_text('retained')
    return dict(mode='six_document_static_KV',updates=0,passes=2,worker_seconds=180,GPU_cap_bytes=12*2**30,
        rank_host_cap_bytes=2*2**30,totals=list(m.memory.TOTALS),decoder_admission=admission,planning_receipt=planning,planning_record=0,
        cases=[dict(physical_gpu=row['physical_gpu'],page_mapping=[row['page_mapping'][str(doc)] for doc in range(6)],
            sequence=row['operation_sequence'],physical_bundles=16) for row in rows],
        source_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()})


def test_plan_requires_fixed_caps_original_six_lengths_and_matching_stage_mapping(tmp_path):
    plan=fixture(tmp_path);assert m.validate_plan(plan) is plan
    for key,value in [('updates',1),('passes',3),('worker_seconds',181),('GPU_cap_bytes',13*2**30),
        ('rank_host_cap_bytes',3*2**30),('totals',[32212]*6)]:
        with pytest.raises(AssertionError):m.validate_plan({**plan,key:value})
    for field,value in [('physical_gpu',6),('physical_bundles',17),('sequence',[]),
        ('page_mapping',[list(reversed(range(16)))]*6)]:
        changed=deepcopy(plan);changed['cases'][3][field]=value
        with pytest.raises(AssertionError):m.validate_plan(changed)


def test_source_or_prerequisite_changes_are_rejected(tmp_path):
    plan=fixture(tmp_path)
    path=next(iter(plan['source_sha256']));open(path,'w').write('changed')
    with pytest.raises(AssertionError):m.validate_plan(plan)
    plan=fixture(tmp_path)
    open(plan['decoder_admission']['path'],'w').write('{}')
    with pytest.raises(AssertionError):m.validate_plan(plan)


def test_schedule_inserts_backward_lifetime_boundaries_without_changing_packet_order():
    sequence=[]
    for doc,total in enumerate(m.memory.TOTALS):
        sequence.extend(['F',doc,start,min(total,start+1024)] for start in range(0,total,1024))
        sequence.extend(['B',doc,start,min(total,start+1024)] for start in reversed(range(0,total,1024)))
    result=list(m.operations(sequence))
    packets=[[('F' if phase=='forward' else 'B'),doc,start,end] for phase,doc,start,end in result if phase in ('forward','backward')]
    assert packets==sequence and len(result)==384+12
    assert [doc for phase,doc,_,_ in result if phase=='begin_backward']==list(range(6))
    assert [doc for phase,doc,_,_ in result if phase=='finish']==list(range(6))
    with pytest.raises(AssertionError):list(m.operations(sequence[:-32]))
