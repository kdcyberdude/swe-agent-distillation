from benchmarks.training_perf import large_sft_canonical_document_interleave_probe as candidate


def test_real_bootstrap_keeps_canonical_loader_and_native_control_selected_parameters():
    original,removed=candidate.source_parts();changed=candidate.source()
    changed=changed.replace("TimeoutError('240second two-document canonical screen')","TimeoutError('300second native token layer screen')")
    changed=changed.replace('signal.alarm(240)','signal.alarm(300)')
    assert changed.replace('    _two_documents({**globals(),**locals()})\n',removed,1)==original
    code=candidate.canonical.canonical.probe_compile(candidate.source(),'canonical_document_fixture','exec')
    assert code.co_name=='<module>'
    assert candidate._run.__globals__['stage'].run is candidate.probe_run
    assert candidate._run.__globals__['stage'].two_documents is candidate.two_documents
    assert "assert len(selected)==12" in changed


def test_interleave_keeps_each_native_order_full_lengths_and_bounded_live_tokens():
    totals=(32212,32101);events=list(candidate.schedule(totals));live=[0,0];peak=0
    for phase,doc,start,end in events:
        if phase=='forward':live[doc]+=end-start
        elif phase=='backward':live[doc]-=end-start
        assert all(value>=0 for value in live)
        peak=max(peak,sum(live))
    assert live==[0,0] and peak==32768
    for doc,total in enumerate(totals):
        blocks=[(s,min(total,s+1024)) for s in range(0,total,1024)]
        assert [(s,e) for p,d,s,e in events if p=='forward' and d==doc]==blocks
        assert [(s,e) for p,d,s,e in events if p=='backward' and d==doc]==blocks[::-1]
        assert sum(p=='begin_backward' and d==doc for p,d,_,_ in events)==1
        assert sum(p=='finish' and d==doc for p,d,_,_ in events)==1
    first_new=next(i for i,row in enumerate(events) if row[:2]==('forward',1))
    assert events[first_new-1]==('backward',0,31744,32212)


def test_actual_canonical_dispatch_resolves_helper_and_scalar_verifier(monkeypatch,tmp_path):
    import ast
    import builtins
    from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
    calls=[]
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda identity:calls.append('checkpoint'))
    def helper(scope):
        assert scope['norms'] is candidate.canonical.pipeline.parent.local.norms
        assert scope['weights'] is candidate.canonical.pipeline.parent.local.weights
        calls.append(dict(plan=scope['plan'],output=scope['output']))
    monkeypatch.setattr(candidate._stage,'two_documents',helper)
    def compile_probe(source,filename,mode):
        assert source==candidate.source() and mode=='exec'
        call=next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id=='_two_documents')
        actual=ast.get_source_segment(source,call)
        return builtins.compile('def run(plan,output):\n assert callable(_verify_checkpoint_scalars)\n '+actual+'\n',filename,mode)
    monkeypatch.setattr(candidate.canonical.canonical,'probe_compile',compile_probe)
    path=candidate.canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(checkpoint_identity=dict(path=str(path)))
    candidate.run(plan,tmp_path)
    assert calls==['checkpoint',dict(plan=plan,output=tmp_path)]
