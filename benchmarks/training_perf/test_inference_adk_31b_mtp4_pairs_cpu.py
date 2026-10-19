import ast
import builtins
import json

import pytest

import inference_adk_31b_mtp4_pairs_cpu as driver


def test_observer_only_change_retains_original_numerical_gate(monkeypatch):
    original = driver.base.history.screen
    calls=[]; compiled=[]
    def compile_source(source,*args):
        compiled.append(source)
        return builtins.compile(source,*args)
    monkeypatch.setattr(driver,'compile',compile_source,raising=False)
    candidate = driver.paired_history_screen(lambda *a:calls.append(a))
    assert candidate is not original and candidate.__globals__['frozen_match'] is driver.base.history.frozen_match
    assert driver.base.history.screen is original and not calls
    # Execute the actual changed observer predicate against legal and illegal
    # geometries, while retaining the original numerical comparison function.
    tree = ast.parse(compiled[0])
    observer = next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp)
        and 'pipeline_batches' in ast.unparse(n.test))
    predicate=builtins.compile(ast.Expression(body=observer.test),'observer','eval')
    def rejected(scheduled,pure,isolated=True):
        row=dict(scheduled=scheduled,pure_decode_request_ids=pure,isolated=isolated,token_budget=1024,
            total_tokens=sum(scheduled.values()),pipeline_batches=7)
        return eval(predicate,dict(useful=[row],isolated=isolated))
    assert not rejected({'a':1024},[]) and not rejected({'a':5,'b':5},['a','b'])
    assert rejected({'a':5,'b':6},['a','b'])
    assert rejected({'a':5,'b':5},['a'])
    assert rejected({'a':5,'b':5},['a','b'],False)
    assert rejected({'a':5,'b':5,'c':5},['a','b','c'])
    assert rejected({'a':512,'b':512},['a','b'])


def test_phase_switch_once_before_completion_and_handler_validation(tmp_path):
    calls=[]
    def post(port,route,payload=None):
        calls.append((route,payload))
        if route == 'collective_rpc':
            return dict(results=[dict(rank=i,enabled=payload['kwargs']['enabled'],handler=driver.HANDLER,pending_cpu_receives=0) for i in range(6)])
        return 'reply'
    phases=driver.PhasePost(post,tmp_path)
    for phase in ('serial_before','isolated6','serial_after'):
        (tmp_path/'request_pipeline_mode.json').write_text(json.dumps(dict(phase=phase)))
        assert phases(1,'v1/completions',{}) == phases(1,'v1/completions',{}) == 'reply'
    toggles=[p['kwargs']['enabled'] for route,p in calls if route=='collective_rpc']
    assert toggles == [False,True,False]
    assert len(phases.changes) == 3 and len(calls) == 9
    with pytest.raises(AssertionError): driver.feedback(lambda *a:dict(results=[]),1,True)


def test_frozen_failure_restores_before_actor_execution(monkeypatch,tmp_path):
    original=driver.base.history.screen,driver.base.campaign
    actors=[]
    monkeypatch.setattr(driver.base,'campaign',lambda *a,**kw:actors.append(a))
    campaign=driver.base.campaign
    def failure(*args,**kwargs): raise ValueError('frozen numerical difference')
    monkeypatch.setattr(driver,'SCREEN',failure)
    with pytest.raises(ValueError,match='frozen numerical difference'):
        driver.screen([],{},tmp_path,None,clock=lambda:0,spec={})
    assert not actors and driver.base.history.screen is original[0] and driver.base.campaign is campaign


def test_run_restores_bindings_on_failure(monkeypatch):
    original=driver.base.configure,driver.base.screen,driver.base.history.PHASES
    def failure(*args):
        assert driver.base.screen is driver.screen and driver.base.configure is driver.configure
        assert driver.base.history.PHASES == driver.PHASES and all(isolated for _,isolated in driver.PHASES)
        raise ValueError('model failure')
    monkeypatch.setattr(driver.base,'run',failure)
    with pytest.raises(ValueError,match='model failure'): driver.run(None,{})
    assert (driver.base.configure,driver.base.screen,driver.base.history.PHASES) == original
