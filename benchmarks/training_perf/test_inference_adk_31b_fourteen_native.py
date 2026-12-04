import json
from types import SimpleNamespace as S

import pytest

import inference_adk_31b_fourteen_native as driver


def test_only_request_capacity_and_private_classes_change(monkeypatch):
    def configure(benchmark,*args):
        benchmark.normalize=lambda value,prepared=None:dict(value,vllm_extra_args=[
            '--max-num-seqs','12','--scheduler-cls',driver.parent.SCHEDULER,
            '--worker-extension-cls',driver.parent.parent.EXTENSION,'--max-num-scheduled-tokens','1024'])
    monkeypatch.setattr(driver,'CONFIGURE',configure)
    benchmark=S();driver.configure(benchmark,{},None)
    assert benchmark.normalize(dict(seed=None))==dict(seed=None,vllm_extra_args=[
        '--max-num-seqs','14','--scheduler-cls',driver.SCHEDULER,
        '--worker-extension-cls',driver.EXTENSION,'--max-num-scheduled-tokens','1024'])


def test_screen_clone_keeps_live_campaign_globals():
    original=driver.cpu.SCREEN;changed=driver.fourteen_screen(original)
    assert changed.__globals__ is original.__globals__
    assert changed is not original


def test_failure_restores_every_private_hook(monkeypatch):
    before=driver.parent.configure,driver.parent.screen,driver.cpu.SCREEN,driver.cpu.HANDLER,driver.BASE.campaign
    def fail(*args):
        assert driver.cpu.HANDLER==driver.HANDLER and driver.BASE.campaign is driver.campaign
        raise ValueError('native failure')
    monkeypatch.setattr(driver.parent,'run',fail)
    with pytest.raises(ValueError,match='native failure'):driver.run(None,{})
    assert (driver.parent.configure,driver.parent.screen,driver.cpu.SCREEN,driver.cpu.HANDLER,driver.BASE.campaign)==before


@pytest.mark.parametrize('blocks,requests',[(24096,14),(26114,12)])
def test_insufficient_memory_or_wrong_capacity_denies_actors(tmp_path,blocks,requests):
    folder=tmp_path/'native_mtp4_lanes12';folder.mkdir()
    rows=[dict(rank=i,max_requests=requests,num_blocks=blocks,capacity=2048,
        max_in_flight_tokens=14336,hybrid_disabled=False) for i in range(6)]
    (folder/'before_KV.json').write_text(json.dumps(dict(results=rows)))
    with pytest.raises(AssertionError):driver.campaign([],{},tmp_path,None,clock=lambda:0)


def test_original_campaign_code_gets_fourteen_lanes(monkeypatch,tmp_path):
    folder=tmp_path/'native_mtp4_lanes12';folder.mkdir()
    (folder/'before_KV.json').write_text(json.dumps(dict(results=[dict(rank=i,max_requests=14,
        num_blocks=24097,capacity=2048,max_in_flight_tokens=14336,hybrid_disabled=False) for i in range(6)])))
    def original(selected,config,directory,worker,*,clock):
        from concurrent.futures import ThreadPoolExecutor
        # The original uses its module-level executor; the fixture below
        # exercises the same private range binding and original worker inputs.
        return dict(scope='six-lane',seen=[worker(i) for i in range(6)])
    monkeypatch.setattr(driver.BASE.native,'campaign',original)
    result=driver.campaign([],{},tmp_path,lambda i:i,clock=lambda:0)
    assert result['seen']==list(range(14)) and result['actor_lanes']==14


def test_actual_parent_chain_uses_fourteen_memory_screen_and_restores(monkeypatch,tmp_path):
    import hashlib
    progress=driver.parent;partial=progress.parent;pfirst=partial.parent;columns=pfirst.parent;cpu=driver.cpu
    before=progress.configure,progress.screen,partial.configure,partial.screen,cpu.SCREEN,cpu.HANDLER,driver.BASE.campaign
    module=tmp_path/'worker.py';module.write_text('CPU fixture');digest=hashlib.sha256(module.read_bytes()).hexdigest()
    spec=dict(scheduler_module=str(module),value_columns_worker_module=str(module),
        value_columns_worker_module_sha256=digest,value_columns_bundle_sha256={module.name:digest})
    monkeypatch.setattr(progress,'controls',lambda *args:dict(qualified=True))
    monkeypatch.setattr(progress,'native',lambda *args:dict(qualified=True))
    monkeypatch.setattr(partial,'witness',lambda *args:[dict(rank=5,skipped_calls=1,delegated_calls=1)])
    rows=[dict(selected_host_launches=1,selected_shapes=[((10,32,512),(4,32,4,512),2)]) for _ in range(6)]
    monkeypatch.setattr(columns,'witness',lambda *args:rows)
    def checked(*args,**kwargs):
        assert cpu.HANDLER==driver.HANDLER and cpu.SCREEN.__globals__ is driver.BASE.screen.__globals__
        return dict(scope='native',passed=True)
    monkeypatch.setattr(columns,'SCREEN',checked)
    monkeypatch.setattr(cpu,'run',lambda args,settings:cpu.screen([],dict(port=1),tmp_path,None,clock=lambda:0,spec=settings))
    result=driver.run(None,spec)
    assert result['passed'] and result['fourteen_resident_screen']['max_requests']==14
    assert (progress.configure,progress.screen,partial.configure,partial.screen,cpu.SCREEN,cpu.HANDLER,driver.BASE.campaign)==before
