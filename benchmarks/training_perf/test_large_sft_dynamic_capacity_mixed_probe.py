import ast
import builtins
from copy import deepcopy
import json
from pathlib import Path

import pytest

from benchmarks.training_perf import large_sft_dynamic_capacity_mixed_probe as m
from benchmarks.training_perf import large_sft_mixed_six_document_probe as original


def test_original_operation_and_control_body_selects_new_stage_in_real_bootstrap(monkeypatch,tmp_path):
    from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
    assert m.mixed_documents.__code__ is m.parent.mixed_documents.__code__
    assert m.mixed_documents.__globals__['mixed'].Stage is m.candidate.Stage
    assert m._stage.run.__globals__['two_documents'] is m.mixed_documents
    canonical=original.parent.parent.parent.canonical;calls=[]
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda identity:calls.append('checkpoint'))
    def helper(scope):
        assert scope['norms'] is canonical.pipeline.parent.local.norms and scope['weights'] is canonical.pipeline.parent.local.weights
        assert scope['_memory'] is m.mixed.memory;calls.append('callback')
    monkeypatch.setattr(m._stage,'two_documents',helper)
    def compile_probe(source,filename,mode):
        assert source==m.source()
        call=next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='_two_documents')
        return builtins.compile('def run(plan,output):\n assert callable(_verify_checkpoint_scalars)\n '+ast.get_source_segment(source,call)+'\n',filename,mode)
    monkeypatch.setattr(canonical.canonical,'probe_compile',compile_probe)
    path=canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    m._run(dict(checkpoint_identity=dict(path=str(path))),tmp_path,'stage')
    assert calls==['checkpoint','callback']


def test_postcheck_requires_seven_warm_shapes_and_no_new_measured_variants(monkeypatch):
    monkeypatch.setattr(m.parent,'check_result',lambda r:dict(original_gates=True))
    report=dict(attempts=[dict(attempt=a,documents=[dict(document=d,execution=dict(layers=[dict(index=6,
        value_cache=dict(dynamic_capacity_pack_variants=(min(7,d+2) if a==0 else 7),
            dynamic_capacity_loaded_pack_variants=(min(7,d+2) if a==0 else 7)))])) for d in range(6)]) for a in range(2)])
    assert m.check_result(report)['exactly7_shapes_warm_and_stable_measured']
    changed=deepcopy(report);changed['attempts'][1]['documents'][0]['execution']['layers'][0]['value_cache']['dynamic_capacity_pack_variants']=8
    with pytest.raises(AssertionError):m.check_result(changed)
    changed=deepcopy(report);changed['attempts'][0]['documents'][5]['execution']['layers'][0]['value_cache']['dynamic_capacity_pack_variants']=6
    with pytest.raises(AssertionError):m.check_result(changed)


def test_admission_requires_real_runtime_compile_proof_and_pinned_codec(monkeypatch,tmp_path):
    monkeypatch.setattr(m.parent,'validate_plan',lambda p:p)
    path=str(Path(m.candidate.cache.bounded.__file__).resolve());source={path:m.sha(path)}
    proof=dict(all6_runtime_capacity_shape_only_compilation_verified=True,compile_only_warmup_preserves_native_records=True,source_sha256=source)
    file=tmp_path/'admission.json'
    def plan():file.write_text(json.dumps(proof));return dict(runtime_capacity_codec=True,bounded_codec_admission=dict(path=str(file)),source_sha256=source)
    assert m.validate_plan(plan())['runtime_capacity_codec']
    proof['all6_runtime_capacity_shape_only_compilation_verified']=False
    with pytest.raises(AssertionError):m.validate_plan(plan())
