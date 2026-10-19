from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_transport_probe as m
from benchmarks.training_perf.test_large_sft_six_document_KV_probe import fixture


def test_memory_only_changes_provenance_keeps_every_original_limit_and_mapping_gate(tmp_path):
    original=m.inspect.getsource(m.memory.validate_plan)
    assert m.source().replace(m.AFTER,m.BEFORE,1)==original
    plan=fixture(tmp_path);proof=tmp_path/'fresh_decoder.json'
    m.write(proof,dict(complete=True,passed=True,decoder_only=True,actual_wire_qualified=False))
    del plan['decoder_admission'];plan.update(fresh_memory_only=True,fresh_local_decoder_proof=dict(path=str(proof),sha256=m.memory.sha(proof)))
    assert m.validate_memory(plan) is plan
    with pytest.raises(AssertionError):m.validate_memory({**plan,'GPU_cap_bytes':13*2**30})
    with pytest.raises(AssertionError):m.validate_memory({**plan,'fresh_memory_only':False})


def test_failed_memory_proof_preserves_receipt_and_never_starts_wire(tmp_path,monkeypatch):
    child=tmp_path/'memory.json';m.write(child,{})
    plan=dict(worker_seconds=360,source_sha256={},memory_plan=dict(path=str(child),sha256=m.memory.sha(child)))
    calls=[]
    def execute(argv,**kwargs):calls.append(argv);return SimpleNamespace(returncode=7)
    monkeypatch.setattr(m.subprocess,'run',execute);output=tmp_path/'failed'
    with pytest.raises(AssertionError,match='memory proof failed'):m.controller(plan,output)
    result=m.read(output/'result.json')
    assert len(calls)==1 and not result['passed'] and result['children'][0]['exit_code']==7
