from types import SimpleNamespace

from benchmarks.training_perf import large_sft_twohelper_pipeline as m


def test_worker_only_changes_dispatch_cache34_and_qualified_statistics_work_audit():
    assert set(m.native.GPU_MLP)-set(m.GPU_MLP)=={34} and len(m.GPU_MLP)==30
    assert m._worker.__code__ is m.parent._worker.__code__
    assert m._worker.__globals__['_make_execution'] is m.make_execution
    assert m._worker.__globals__['schedule'].GPU_MLP==m.GPU_MLP
    assert m.make_execution.__globals__['training'].Overlap is m.Overlap
    assert m.rank_main.__globals__['_worker'] is m._worker
    assert m.rank_main.__globals__['anchors'].binding is m.root_binding
    assert m._native_validate.__globals__['validate_plan'] is m.validate_plan
    assert m._native_validate.__globals__['audit_source'] is m.audit_source
    assert m._native_validate.__globals__['GPU_MLP']==m.GPU_MLP
    assert m.audit_source().replace('statistics.planes(TOKENS[document])*(2 if rank==4 else 4)','statistics.planes(TOKENS[document])*4',1)==m.native.audit_source()
    assert m.native_validator_source().replace('(cached,local,global_scopes)==(540,900,180)','(cached,local,global_scopes)==(558,900,180)',1)==__import__('inspect').getsource(m.native.validate_results)


def test_helpers_begin_before_original_program_and_drain_before_it_returns(monkeypatch):
    calls=[];result=object()
    monkeypatch.setattr(m.parent.Overlap,'execute',lambda execution,scope:calls.append('original_packets') or result)
    execution=m.Overlap.__new__(m.Overlap)
    execution.helpers=SimpleNamespace(begin=lambda repetition:calls.append(('begin',repetition)),
        finish=lambda:calls.append('EOF_drain') or dict(closed=True))
    scope=dict(repetition=1,report={})
    assert execution.execute(scope) is result
    assert calls==[('begin',1),'original_packets','EOF_drain']
    assert scope['report']['attention_helpers']==[dict(closed=True)]


def test_whole_KV_submission_occurs_after_original_full_forward_packet(monkeypatch):
    calls=[];result=object();argument=object()
    def original(*args):calls.append(('original',args[1:]));return result
    monkeypatch.setattr(m.parent.Overlap,'timed',original)
    execution=m.Overlap.__new__(m.Overlap)
    execution.helpers=SimpleNamespace(rank=4,forward_complete=lambda doc:calls.append(('whole_doc_KV',doc)))
    assert execution.timed('forward',2,31744,32212,argument,argument) is result
    assert calls==[('original',('forward',2,31744,32212,argument,argument)),('whole_doc_KV',2)]
    calls.clear();execution.timed('forward',2,0,1024,argument)
    assert len(calls)==1
