import ast
import builtins

from benchmarks.training_perf import large_sft_shared_global_stage_probe as module


def test_global59_controls_keep_same_math_inputs_and_all_byte_gates():
    source=module.source()
    for before,after,count in reversed(module.BOOTSTRAP_SEAMS):
        assert source.count(after)==count;source=source.replace(after,before,count)
    assert source==module.parent.source()
    source=module.operation_source()
    assert '_shared.Stage(torch,policy,(59,),native' in source
    assert 'GPU_MLP=()' in source and 'len(checks)==6' in source
    assert "len(report['checks'])==384" in source
    assert 'all_gradient_bytes=bits' in source and 'all_input_gradient_bytes=bits' in source
    assert "control_attention='screened_single_BF16_global_products'" in source
    assert "finished_FP32_pending_bytes_released" in source and 'native_QKV_lookahead' not in source
    assert module.two_documents.__globals__['_shared'] is module.shared
    assert module.two_documents.__globals__['schedule'] is module.parent.schedule


def test_actual_global_canonical_dispatch_resolves_scalar_verifier_and_full_helpers(monkeypatch,tmp_path):
    from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
    calls=[]
    canonical=module.parent.parent.canonical
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda identity:calls.append('checkpoint'))
    def helper(scope):
        assert scope['norms'] is canonical.pipeline.parent.local.norms
        assert scope['weights'] is canonical.pipeline.parent.local.weights
        calls.append((scope['plan'],scope['output']))
    monkeypatch.setattr(module._stage,'two_documents',helper)
    def compile_probe(source,filename,mode):
        assert source==module.source() and mode=='exec' and 'assert len(selected)==2' in source
        call=next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id=='_two_documents')
        return builtins.compile('def run(plan,output):\n assert callable(_verify_checkpoint_scalars)\n '+ast.get_source_segment(source,call)+'\n',filename,mode)
    monkeypatch.setattr(canonical.canonical,'probe_compile',compile_probe)
    path=canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(checkpoint_identity=dict(path=str(path)))
    module.run(plan,tmp_path)
    assert calls==['checkpoint',(plan,tmp_path)]
