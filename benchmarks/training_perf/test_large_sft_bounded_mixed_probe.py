import ast
import builtins
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.training_perf import large_sft_bounded_mixed_probe as m


def test_original_operation_body_control_bytes_and_stage_binding_are_retained():
    assert m.mixed_documents.__code__ is m.parent.mixed_documents.__code__
    assert m.mixed_documents.__globals__['mixed'].Stage is m.candidate.Stage
    assert {k:v for k,v in m.mixed_documents.__globals__.items() if k!='mixed'}=={k:v for k,v in m.parent.mixed_documents.__globals__.items() if k!='mixed'}
    assert m._stage.two_documents is m.mixed_documents and m._run.__globals__['stage'] is m._stage
    assert m._stage.run.__globals__['two_documents'] is m.mixed_documents and m.source is m.parent.source


def test_actual_bootstrap_dispatches_candidate_callback_with_original_checkpoint_norm_and_weights(monkeypatch,tmp_path):
    from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
    canonical=m.parent.parent.parent.parent.canonical;calls=[]
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda identity:calls.append('checkpoint'))
    def helper(scope):
        assert scope['norms'] is canonical.pipeline.parent.local.norms
        assert scope['weights'] is canonical.pipeline.parent.local.weights
        assert scope['_memory'] is m.mixed.memory
        calls.append((scope['plan'],scope['output']))
    monkeypatch.setattr(m._stage,'two_documents',helper)
    def compile_probe(source,filename,mode):
        assert source==m.source() and mode=='exec'
        call=next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id=='_two_documents')
        return builtins.compile('def run(plan,output):\n assert callable(_verify_checkpoint_scalars)\n '+ast.get_source_segment(source,call)+'\n',filename,mode)
    monkeypatch.setattr(canonical.canonical,'probe_compile',compile_probe)
    path=canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(checkpoint_identity=dict(path=str(path)));m._run(plan,tmp_path,'stage')
    assert calls==['checkpoint',(plan,tmp_path)]


def test_completed_result_requires_native_capacity_then_checked_exact_release_for_each_document():
    capacity={str(s):dict(capacity=64,values=1) for s in range(0,32212,1024)}
    attempts=[]
    for number in range(2):
        documents=[]
        for doc in range(6):
            proof=dict(native_warm_learning=number==0,record_encodes=32,record_decodes=32,overflow_checks=number,
                passed_before_first_decode=number==1,all_groups_and_flags_released=True)
            layers=[dict(index=i,value_cache={} if i!=6 else dict(bounded_lossless_codec=proof,warm_record_capacities=capacity)) for i in (4,5,6)]
            documents.append(dict(document=doc,execution=dict(layers=layers)))
        attempts.append(dict(attempt=number,documents=documents))
    report=dict(attempts=attempts);assert m.check_result(report)['bounded_records_exact']==192
    changed=deepcopy(report);changed['attempts'][1]['documents'][5]['execution']['layers'][2]['value_cache']['bounded_lossless_codec']['passed_before_first_decode']=False
    with pytest.raises(AssertionError):m.check_result(changed)


def test_plan_rejects_unadmitted_codec_or_changed_source_identity(monkeypatch,tmp_path):
    monkeypatch.setattr(m.parent,'validate_plan',lambda p:p)
    sources={str(Path(module.__file__).resolve()):m.sha(module.__file__) for module in (m.candidate.cache.bounded,m.candidate.cache.bounded.native)}
    path=tmp_path/'codec.json'
    proof=dict(admitted=True,all6_actual_records_and_all_bits_exact=True,all6_overflows_rejected_and_canaries_intact=True,source_sha256=sources)
    def plan():
        path.write_text(json.dumps(proof));return dict(source_sha256=sources,bounded_codec_admission=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert m.validate_plan(plan())['source_sha256']==sources
    proof['admitted']=False
    with pytest.raises(AssertionError):m.validate_plan(plan())
    proof['admitted']=True;proof['source_sha256']={k:'0'*64 for k in sources}
    with pytest.raises(AssertionError):m.validate_plan(plan())


def test_postcheck_failure_marks_retained_result_failed(monkeypatch,tmp_path):
    monkeypatch.setattr(m,'validate_plan',lambda p:p)
    path=tmp_path/'result.json'
    monkeypatch.setattr(m,'_run',lambda *args:path.write_text(json.dumps(dict(passed=True,attempts=[]))))
    with pytest.raises(AssertionError):m.run({},tmp_path)
    result=json.loads(path.read_text())
    assert not result['passed'] and result['bounded_codec_error']['type']=='AssertionError'
