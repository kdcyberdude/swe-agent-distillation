import hashlib
from types import SimpleNamespace as S

import pytest

import inference_adk_31b_value_columns_native as driver


def test_configure_changes_only_worker_extension(monkeypatch):
    def configure(benchmark,*args):
        benchmark.normalize=lambda config,prepared=None:dict(config,vllm_extra_args=['--scheduler-cls',driver.parent.pairs.SCHEDULER,'--worker-extension-cls',driver.parent.EXTENSION])
    monkeypatch.setattr(driver,'CONFIGURE',configure)
    benchmark=S();driver.configure(benchmark,{},None)
    assert benchmark.normalize(dict(port=7))==dict(port=7,vllm_extra_args=['--scheduler-cls',driver.parent.pairs.SCHEDULER,'--worker-extension-cls',driver.EXTENSION])


def test_original_frozen_failure_propagates_and_no_actor_is_substituted(monkeypatch,tmp_path):
    calls=[]
    def witness(*args):calls.append(args[-1]);return []
    def failure(*args,**kwargs):raise ValueError('Original frozen gate failed')
    monkeypatch.setattr(driver,'witness',witness);monkeypatch.setattr(driver,'SCREEN',failure)
    with pytest.raises(ValueError,match='Original frozen gate failed'):
        driver.screen([],{},tmp_path,None,clock=lambda:0,spec={})
    assert calls==['before','after']


def test_success_requires_actual_paired_selection_on_every_rank(monkeypatch,tmp_path):
    monkeypatch.setattr(driver,'witness',lambda *args:[dict(selected_host_launches=1,selected_shapes=[((5,32,512),(4,32,4,512),1)]) for _ in range(6)])
    monkeypatch.setattr(driver,'SCREEN',lambda *args,**kwargs:dict(scope='original'))
    with pytest.raises(AssertionError):driver.screen([],{},tmp_path,None,clock=lambda:0,spec={})


def test_missing_pair_witness_stops_before_actor_admission(monkeypatch,tmp_path):
    actors=[]
    monkeypatch.setattr(driver.parent.base,'campaign',lambda *a,**kw:actors.append(a))
    original=driver.parent.base.campaign
    monkeypatch.setattr(driver,'witness',lambda *args:[dict(selected_host_launches=1,selected_shapes=[((5,32,512),(4,32,4,512),1)]) for _ in range(6)])
    def screen(*args,**kwargs):return driver.parent.base.campaign(*args)
    monkeypatch.setattr(driver,'SCREEN',screen)
    with pytest.raises(AssertionError):driver.screen([],{},tmp_path,None,clock=lambda:0,spec={})
    assert not actors and driver.parent.base.campaign is original


def test_run_restores_private_bindings_on_failure(monkeypatch,tmp_path):
    module=tmp_path/'worker.py';module.write_text('fixture')
    spec=dict(scheduler_module=str(module),value_columns_worker_module=str(module),
        value_columns_worker_module_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),
        value_columns_bundle_sha256={module.name:hashlib.sha256(module.read_bytes()).hexdigest()})
    before=driver.parent.configure,driver.parent.screen
    def failure(*args):
        assert driver.parent.configure is driver.configure and driver.parent.screen is driver.screen
        raise ValueError('startup')
    monkeypatch.setattr(driver.parent,'run',failure)
    with pytest.raises(ValueError,match='startup'):driver.run(None,spec)
    assert (driver.parent.configure,driver.parent.screen)==before


def test_changed_copied_helper_rejected_before_model_start(monkeypatch,tmp_path):
    module=tmp_path/'worker.py';module.write_text('worker')
    helper=tmp_path/'helper.py';helper.write_text('expected')
    spec=dict(scheduler_module=str(module),value_columns_worker_module=str(module),
        value_columns_worker_module_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),
        value_columns_bundle_sha256={helper.name:hashlib.sha256(helper.read_bytes()).hexdigest()})
    helper.write_text('changed');calls=[]
    monkeypatch.setattr(driver.parent,'run',lambda *args:calls.append(args))
    with pytest.raises(AssertionError):driver.run(None,spec)
    assert not calls
