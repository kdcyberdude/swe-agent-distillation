import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_overlap_wire_probe as m
from benchmarks.training_perf.test_large_sft_overlap_wire_schedule import compiled


def fixture(tmp_path):
    path=tmp_path/'programs.json';path.write_text(json.dumps(dict(records=[dict(repetition=1,variant='last_stage_natural_cap',compiled=compiled())])))
    source=tmp_path/'source.py';source.write_text('retained')
    return dict(mode='overlap_wire_packets',updates=0,passes=2,worker_seconds=120,GPU_cap_bytes=6*2**30,rank_host_cap_bytes=2*2**30,
        wire_programs=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),wire_record=0,
        source_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()})


def test_only_bounded_two_pass_original_natural_program_is_admitted(tmp_path):
    plan=fixture(tmp_path);checked=m.validate_plan(plan)
    assert len(checked['messages'])==1920 and len(checked['programs'])==6
    for key,value in [('updates',1),('passes',3),('worker_seconds',121),('GPU_cap_bytes',7*2**30),('rank_host_cap_bytes',3*2**30)]:
        with pytest.raises(AssertionError):m.validate_plan({**plan,key:value})


def test_modified_program_or_source_bytes_are_rejected(tmp_path):
    plan=fixture(tmp_path)
    with open(plan['wire_programs']['path'],'a') as output:output.write(' ')
    with pytest.raises(AssertionError):m.validate_plan(plan)
    plan=fixture(tmp_path)
    with open(next(iter(plan['source_sha256'])),'a') as output:output.write('changed')
    with pytest.raises(AssertionError):m.validate_plan(plan)
