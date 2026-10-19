import ast
import builtins
import json

import pytest

import inference_adk_31b_mtp4_small_budget as driver


def test_actual_observer_accepts_only_predeclared_shapes(monkeypatch):
    compiled=[]
    def compile_source(source,*args):
        compiled.append(source); return builtins.compile(source,*args)
    monkeypatch.setattr(driver,'compile',compile_source,raising=False)
    original=driver.parent.base.history.screen
    candidate=driver.paired_history_screen(lambda *a:None)
    assert candidate.__globals__['frozen_match'] is original.__globals__['frozen_match']
    observer=next(n for n in ast.walk(ast.parse(compiled[0])) if isinstance(n,ast.If)
        and isinstance(n.test,ast.BoolOp) and 'pipeline_batches' in ast.unparse(n.test))
    predicate=builtins.compile(ast.Expression(body=observer.test),'observer','eval')
    def rejected(phase,budget,scheduled,pure=()):
        row=dict(isolated=True,token_budget=budget,total_tokens=sum(scheduled.values()),
            scheduled=scheduled,pure_decode_request_ids=pure,pipeline_batches=7)
        return eval(predicate,dict(useful=[row],phase=phase,isolated=True))
    assert not rejected('isolated6',256,{'a':256})
    assert not rejected('isolated6',256,{'a':5,'b':5},('a','b'))
    assert not rejected('serial_before',1024,{'a':1024})
    assert rejected('isolated6',1024,{'a':256})
    assert rejected('isolated6',256,{'a':257})
    assert rejected('isolated6',256,{'a':128,'b':128},('a','b'))
    assert rejected('isolated6',256,{'a':5,'b':5},('a',))
    assert driver.parent.base.history.screen is original


def test_all_phases_keep_cpu_transport_and_switch_budget_before_request(tmp_path):
    calls=[]
    def post(port,route,payload=None):
        if route=='collective_rpc':
            assert payload['kwargs']['enabled'] is True
            return dict(results=[dict(rank=i,enabled=True,handler=driver.parent.HANDLER,pending_cpu_receives=0) for i in range(6)])
        calls.append(json.loads((tmp_path/'request_pipeline_mode.json').read_text()))
        return 'reply'
    phases=driver.PhasePost(post,tmp_path)
    for phase in ('serial_before','isolated6','serial_after'):
        (tmp_path/'request_pipeline_mode.json').write_text(json.dumps(dict(phase=phase,isolated=True,token_budget=1024)))
        assert phases(1,'v1/completions',{}) == phases(1,'v1/completions',{}) == 'reply'
    assert [r['token_budget'] for r in calls] == [1024,1024,256,256,1024,1024]
    assert len(phases.changes)==3


def test_gate_failure_restores_bindings_and_never_runs_actors(monkeypatch,tmp_path):
    import hashlib
    module=tmp_path/'scheduler.py';module.write_text('CPU fixture')
    spec=dict(small_budget_module=str(module),scheduler_module=str(module),small_budget_module_sha256=hashlib.sha256(module.read_bytes()).hexdigest())
    before=driver.parent.configure,driver.parent.PhasePost,driver.parent.paired_history_screen,driver.parent.base.campaign
    def failure(*args):
        assert driver.parent.configure is driver.configure
        assert driver.parent.base.campaign is driver.campaign
        raise ValueError('Frozen gate fails')
    monkeypatch.setattr(driver.parent,'run',failure)
    with pytest.raises(ValueError,match='Frozen gate fails'):driver.run(None,spec)
    assert (driver.parent.configure,driver.parent.PhasePost,driver.parent.paired_history_screen,driver.parent.base.campaign)==before
