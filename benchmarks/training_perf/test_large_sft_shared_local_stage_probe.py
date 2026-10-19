from types import SimpleNamespace

from benchmarks.training_perf import large_sft_shared_local_stage_probe as module


def test_three_document_schedule_fills40_records_and_recycles_only_a_closed_state():
    live=set();seen=set();finished=[];peak=0;reset=[]
    forward={doc:[] for doc in range(3)};backward={doc:[] for doc in range(3)}
    for phase,doc,start,end in module.schedule([32212,32101]):
        if phase=='forward':
            live.add((doc,start));seen.add((doc,start));forward[doc].append(start);peak=max(peak,len(live))
        elif phase=='backward':
            assert (doc,start) in live;live.remove((doc,start));backward[doc].append(start)
        elif phase=='finish':
            assert not any(key[0]==doc for key in live);finished.append(doc)
        elif phase=='recycle':
            assert finished==[0] and any(key[0]==1 for key in live);reset.append(doc)
    assert peak==40 and len(seen)==96 and not live and finished==[0,1,2] and reset==[2]
    for doc in range(3):assert len(forward[doc])==32 and backward[doc]==forward[doc][::-1]


def test_real_canonical_dispatch_keeps_controls_and_all_finite_byte_and_LoRA_gates():
    source=module.operation_source()
    assert 'torch.autograd.grad(y,(x,*parameters)' in source
    assert 'all_gradient_bytes=bits' in source and 'all_output_bytes=bits' in source
    assert 'all_input_gradient_bytes=bits' in source and 'len(checks)==36' in source
    assert "len(report['checks'])==384" in source
    assert module.two_documents.__globals__['_shared'] is module.shared
    assert module._run.__globals__['stage'] is module._stage


def test_recycle_changes_only_completed_slot_and_stale_visit_is_rejected():
    calls=[]
    state=object.__new__(module.Documents)
    state.bound=True;state.busy=False;state.active=[1];state.finished={0};state.visits=[0,1]
    state.execution=SimpleNamespace(recycle=lambda *args:calls.append((state.active[0],*args)))
    module.Documents.recycle(state,0,32212,'positions',2)
    assert calls==[(0,32212,'positions',2)] and state.visits==[2,1] and not state.finished and not state.busy
    import pytest
    with pytest.raises(AssertionError,match='Stale'):state.call(0,'forward')


def test_real_canonical_bootstrap_resolves_actual_helper_norms_weights_and_checkpoint(monkeypatch,tmp_path):
    import ast
    import builtins
    from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
    calls=[]
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda identity:calls.append('checkpoint'))
    def helper(scope):
        assert scope['norms'] is module.parent.canonical.pipeline.parent.local.norms
        assert scope['weights'] is module.parent.canonical.pipeline.parent.local.weights
        calls.append((scope['plan'],scope['output']))
    monkeypatch.setattr(module._stage,'two_documents',helper)
    def compile_probe(source,filename,mode):
        assert source==module.source() and mode=='exec'
        call=next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id=='_two_documents')
        return builtins.compile('def run(plan,output):\n assert callable(_verify_checkpoint_scalars)\n '+ast.get_source_segment(source,call)+'\n',filename,mode)
    monkeypatch.setattr(module.parent.canonical.canonical,'probe_compile',compile_probe)
    path=module.parent.canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(checkpoint_identity=dict(path=str(path)))
    module.run(plan,tmp_path)
    assert calls==['checkpoint',(plan,tmp_path)]
