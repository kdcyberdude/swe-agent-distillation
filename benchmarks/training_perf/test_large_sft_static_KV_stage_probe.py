import ast
import builtins
import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_static_KV_stage_probe as module


def test_source_inversion_preserves_controls_inputs_gradients_and_all_original_gates():
    for changed,original,seams in ((module.source(),module.parent.source(),module.BOOTSTRAP_SEAMS),
        (module.operation_source(),module.parent.operation_source(),module.OPERATION_SEAMS)):
        for before,after,count in reversed(seams):
            assert changed.count(after)==count;changed=changed.replace(after,before,count)
        assert changed==original
    source=module.operation_source()
    assert source.index('execution.recycle(total,')<source.index('site.begin()')<source.index('execution=_Documents')
    assert source.index('release_alias_views()')<source.index('torch.cuda.synchronize()')<source.index('site.close()')
    for phrase in ("len(report['checks'])==384",'len(checks)==6','all_gradient_bytes=bits',
        'all_input_gradient_bytes=bits','finished_FP32_pending_bytes_released'):
        assert phrase in source
    assert module.two_documents.__globals__['_shared'] is module.shared
    assert module.two_documents.__globals__['schedule'] is module.parent.parent.schedule


def test_missing_failed_changed_mapping_or_modified_prerequisite_is_rejected(tmp_path):
    path=tmp_path/'proof.json';mapping=[list(range(16)),list(range(16,21))+list(range(15,4,-1)),list(range(16))]
    evidence=dict(admitted=True,both_architectures_all_causal_prefixes_exact=True,page_mapping=mapping)
    def plan():
        path.write_text(json.dumps(evidence))
        return dict(physical_gpu=2,static_alias_physical_bytes=module.shared.attention.alias.PHYSICAL,
            static_alias_mapping=mapping,static_alias_operation_admission=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    good=plan();assert module.validate_plan(good) is good
    evidence['admitted']=False
    with pytest.raises(AssertionError):module.validate_plan(plan())
    evidence['admitted']=True;evidence['page_mapping']=mapping[::-1]
    # Reverse rows0/2 are identical; change the physical color order instead.
    evidence['page_mapping']=[row[::-1] for row in mapping]
    with pytest.raises(AssertionError):module.validate_plan(plan())
    evidence['page_mapping']=mapping;good=plan();path.write_text('{}')
    with pytest.raises(AssertionError):module.validate_plan(good)


def test_actual_bootstrap_dispatch_keeps_checkpoint_verifier_and_memory_accounting(monkeypatch,tmp_path):
    from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
    canonical=module.parent.parent.parent.canonical;calls=[]
    monkeypatch.setattr(module,'validate_plan',lambda plan:plan)
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda identity:calls.append('checkpoint'))
    def helper(scope):
        assert scope['norms'] is canonical.pipeline.parent.local.norms
        assert scope['weights'] is canonical.pipeline.parent.local.weights
        calls.append((scope['plan'],scope['output']))
    monkeypatch.setattr(module._stage,'two_documents',helper)
    def compile_probe(source,filename,mode):
        assert source==module.source() and '(cap-external_KV)/props.total_memory' in source
        assert 'max_memory_reserved()+external_KV<=cap' in source
        call=next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id=='_two_documents')
        return builtins.compile('def run(plan,output):\n assert callable(_verify_checkpoint_scalars)\n '+ast.get_source_segment(source,call)+'\n',filename,mode)
    monkeypatch.setattr(canonical.canonical,'probe_compile',compile_probe)
    path=canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(checkpoint_identity=dict(path=str(path)))
    module.run(plan,tmp_path)
    assert calls==['checkpoint',(plan,tmp_path)]
