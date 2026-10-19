from types import SimpleNamespace as S

import pytest

import inference_adk_31b_progress_native as driver


def test_launch_changes_only_scheduler_observer(monkeypatch):
    def configure(benchmark,*args):benchmark.normalize=lambda config,prepared=None:dict(config,
        vllm_extra_args=['--scheduler-cls',driver.parent.parent.SCHEDULER,'--worker-extension-cls',driver.parent.EXTENSION])
    monkeypatch.setattr(driver,'CONFIGURE',configure)
    benchmark=S();driver.configure(benchmark,{},None)
    assert benchmark.normalize(dict(port=1))==dict(port=1,vllm_extra_args=[
        '--scheduler-cls',driver.SCHEDULER,'--worker-extension-cls',driver.parent.EXTENSION])


def test_original_failure_restores_private_hooks(monkeypatch):
    before=driver.parent.configure,driver.parent.screen
    def fail(*args):
        assert driver.parent.configure is driver.configure and driver.parent.screen is driver.screen
        raise ValueError('native failure')
    monkeypatch.setattr(driver.parent,'run',fail)
    with pytest.raises(ValueError,match='native failure'):driver.run(None,{})
    assert (driver.parent.configure,driver.parent.screen)==before


def test_bad_control_conservation_prevents_actor_admission(monkeypatch,tmp_path):
    original=driver.BASE.campaign;called=[]
    def reject(directory):raise ValueError('control tokens')
    monkeypatch.setattr(driver,'controls',reject)
    monkeypatch.setattr(driver.BASE,'campaign',lambda *args,**kwargs:called.append('actors'))
    campaign=driver.BASE.campaign
    monkeypatch.setattr(driver,'SCREEN',lambda *args,**kwargs:driver.BASE.campaign())
    with pytest.raises(ValueError,match='control tokens'):driver.screen(None,{},tmp_path,None,clock=None,spec={})
    assert called==[] and driver.BASE.campaign is campaign


def test_completed_actors_require_native_API_correspondence(monkeypatch,tmp_path):
    events=[];result=dict(scope='original')
    monkeypatch.setattr(driver,'controls',lambda directory:events.append('control'))
    monkeypatch.setattr(driver.BASE,'campaign',lambda *args,**kwargs:events.append('actors') or result)
    monkeypatch.setattr(driver,'SCREEN',lambda *args,**kwargs:driver.BASE.campaign())
    def fail(directory,received):
        assert received is result;events.append('native correspondence');raise ValueError('API IDs')
    monkeypatch.setattr(driver,'native',fail)
    with pytest.raises(ValueError,match='API IDs'):driver.screen(None,{},tmp_path,None,clock=None,spec={})
    assert events==['control','actors','native correspondence']


def test_actual_private_parent_chain_preserves_all_bindings(monkeypatch,tmp_path):
    import hashlib
    partial=driver.parent;pfirst=partial.parent;columns=pfirst.parent;cpu=columns.parent
    before=partial.configure,partial.screen,pfirst.configure,columns.configure,columns.screen,cpu.configure,cpu.screen
    module=tmp_path/'worker.py';module.write_text('CPU fixture');digest=hashlib.sha256(module.read_bytes()).hexdigest()
    spec=dict(scheduler_module=str(module),value_columns_worker_module=str(module),
        value_columns_worker_module_sha256=digest,value_columns_bundle_sha256={module.name:digest})
    monkeypatch.setattr(driver,'controls',lambda *args:dict(qualified=True))
    monkeypatch.setattr(driver,'native',lambda *args:dict(qualified=True))
    monkeypatch.setattr(partial,'witness',lambda *args:[dict(rank=5,skipped_calls=1,delegated_calls=1)])
    rows=[dict(selected_host_launches=1,selected_shapes=[((10,32,512),(4,32,4,512),2)]) for _ in range(6)]
    monkeypatch.setattr(columns,'witness',lambda *args:rows)
    monkeypatch.setattr(driver.BASE,'campaign',lambda *a,**k:dict(scope='native',passed=True))
    campaign=driver.BASE.campaign
    monkeypatch.setattr(columns,'SCREEN',lambda *args,**kwargs:driver.BASE.campaign())
    monkeypatch.setattr(cpu,'run',lambda args,settings:cpu.screen([],dict(port=1),tmp_path,None,clock=lambda:0,spec=settings))
    result=driver.run(None,spec)
    assert result['passed'] and result['step_progress_observer']['qualified']
    assert driver.BASE.campaign is campaign
    assert (partial.configure,partial.screen,pfirst.configure,columns.configure,columns.screen,cpu.configure,cpu.screen)==before


@pytest.mark.parametrize('tampered',[False,True])
def test_runtime_contract_accepts_only_exact_logging_delta(monkeypatch,tmp_path,tampered):
    import copy,hashlib
    original=tmp_path/'original.py'
    # A valid source fragment with the frozen finish-call suffix.
    original.write_text("def record(response,kwargs):\n    append('provider',dict(type='finish',streaming=bool(kwargs.get('stream'))))\n")
    prepared=tmp_path/'prepared';prepared.mkdir();actual=prepared/'runtime.py'
    actual.write_text(driver.patch_runtime(original.read_text()))
    if tampered:actual.write_text(actual.read_text()+"\nchanged_sampling = True\n")
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    spec=dict(progress_runtime_original=str(original),progress_runtime_original_sha256=digest(original),
        prepared=str(prepared),prepared_sources_sha256={'runtime.py':digest(actual),'other.py':'original_digest'},
        overrides=dict(seed=42))
    unchanged=copy.deepcopy(spec);seen=[]
    def baseline(view):
        expected=copy.deepcopy(spec);expected['prepared_sources_sha256']['runtime.py']=digest(original)
        assert view==expected;seen.append(True);return 'original validation'
    monkeypatch.setattr(driver,'QUALIFIED_CONTRACT',baseline)
    if tampered:
        with pytest.raises(AssertionError):driver.qualified_contract(spec)
        assert seen==[]
    else:assert driver.qualified_contract(spec)=='original validation' and seen==[True]
    assert spec==unchanged
