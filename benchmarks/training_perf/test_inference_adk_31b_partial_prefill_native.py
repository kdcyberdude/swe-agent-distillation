from types import SimpleNamespace as S

import pytest

import inference_adk_31b_partial_prefill_native as driver


def test_launch_keeps_prefill_first_and_changes_only_worker(monkeypatch):
    def configure(benchmark,*args):
        benchmark.normalize=lambda config,prepared=None:dict(config,vllm_extra_args=[
            '--scheduler-cls',driver.parent.SCHEDULER,'--worker-extension-cls',driver.parent.parent.EXTENSION])
    monkeypatch.setattr(driver,'CONFIGURE',configure)
    benchmark=S();driver.configure(benchmark,{},None)
    assert benchmark.normalize(dict(port=1))==dict(port=1,vllm_extra_args=[
        '--scheduler-cls',driver.parent.SCHEDULER,'--worker-extension-cls',driver.EXTENSION])


def test_original_failure_restores_both_private_bindings(monkeypatch):
    original=driver.parent.configure,driver.parent.parent.screen
    def failed(*args):
        assert driver.parent.configure is driver.configure and driver.parent.parent.screen is driver.screen
        raise ValueError('Original gate')
    monkeypatch.setattr(driver.parent,'run',failed)
    with pytest.raises(ValueError,match='Original gate'):driver.run(None,{})
    assert (driver.parent.configure,driver.parent.parent.screen)==original


def test_actor_gate_requires_actual_skips_and_keeps_arguments(monkeypatch,tmp_path):
    seen=[];selected=object();config=dict(port=1);worker=object();clock=object();spec=object()
    def witness(config,directory,edge):
        seen.append(edge);return [dict(rank=5,skipped_calls=1,delegated_calls=1)]
    monkeypatch.setattr(driver,'witness',witness)
    campaign=lambda *a,**k:seen.append((a,k)) or dict(scope='native')
    monkeypatch.setattr(driver.BASE,'campaign',campaign)
    def screen(*args,**kwargs):return driver.BASE.campaign(*args,**kwargs)
    monkeypatch.setattr(driver,'SCREEN',screen)
    result=driver.screen(selected,config,tmp_path,worker,clock=clock,spec=spec)
    assert seen[:2]==['before','after_frozen'] and seen[-1]=='after'
    assert seen[2]==((selected,config,tmp_path,worker),dict(clock=clock,spec=spec))
    assert driver.BASE.campaign is campaign and result['scope'].startswith('native')


def test_actor_not_admitted_when_no_unused_work_was_selected(monkeypatch,tmp_path):
    monkeypatch.setattr(driver,'witness',lambda *args:[dict(rank=5,skipped_calls=0,delegated_calls=1)])
    def unexpected(*args,**kwargs):raise RuntimeError('Actor admitted')
    monkeypatch.setattr(driver.BASE,'campaign',unexpected)
    monkeypatch.setattr(driver,'SCREEN',lambda *args,**kwargs:driver.BASE.campaign())
    with pytest.raises(AssertionError):driver.screen(None,{},tmp_path,None,clock=None,spec=None)
    assert driver.BASE.campaign is unexpected


def test_real_private_parent_chain_does_not_recurse(monkeypatch,tmp_path):
    import hashlib
    pfirst=driver.parent;columns=pfirst.parent;cpu=columns.parent
    before=pfirst.configure,columns.configure,columns.screen,cpu.configure,cpu.screen,driver.BASE.campaign
    module=tmp_path/'worker.py';module.write_text('CPU fixture');digest=hashlib.sha256(module.read_bytes()).hexdigest()
    spec=dict(scheduler_module=str(module),value_columns_worker_module=str(module),
        value_columns_worker_module_sha256=digest,value_columns_bundle_sha256={module.name:digest})
    monkeypatch.setattr(driver,'witness',lambda *args:[dict(rank=5,skipped_calls=1,delegated_calls=1)])
    rows=[dict(selected_host_launches=1,selected_shapes=[((10,32,512),(4,32,4,512),2)]) for _ in range(6)]
    monkeypatch.setattr(columns,'witness',lambda *args:rows)
    monkeypatch.setattr(columns,'SCREEN',lambda *args,**kwargs:dict(scope='original',passed=True))
    def boundary(args,settings):return cpu.screen([],dict(port=1),tmp_path,None,clock=lambda:0,spec=settings)
    monkeypatch.setattr(cpu,'run',boundary)
    assert driver.run(None,spec)['passed']
    assert (pfirst.configure,columns.configure,columns.screen,cpu.configure,cpu.screen,driver.BASE.campaign)==before
