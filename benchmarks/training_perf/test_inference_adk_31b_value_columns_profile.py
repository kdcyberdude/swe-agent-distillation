import json

import pytest

from inference_adk_31b_value_columns_profile import profile_campaign,screen
import inference_adk_31b_value_columns_profile as driver


@pytest.mark.parametrize('failure',[False,True])
def test_native_capture_balances_control_and_preserves_arguments(tmp_path,failure):
    (tmp_path/'cuda_trace').mkdir();events=[];sentinel=object()
    def post(port,route):events.append(route)
    def campaign(*args,**kwargs):
        assert args==(sentinel,) and kwargs==dict(clock=sentinel)
        events.append('actors')
        if failure:raise ValueError('actor failure')
        return sentinel
    run=profile_campaign(campaign,post,dict(port=1),tmp_path)
    if failure:
        with pytest.raises(ValueError,match='actor failure'):run(sentinel,clock=sentinel)
    else:assert run(sentinel,clock=sentinel) is sentinel
    assert events==['start_profile','actors','stop_profile']
    assert [r['action'] for r in json.loads((tmp_path/'cuda_trace/control.json').read_text())['events']]==['start_profile','stop_profile']


def test_failed_quality_gate_restores_campaign_without_starting_profile(monkeypatch,tmp_path):
    base=driver.parent.parent.base;original=base.campaign
    def failure(*args,**kwargs):raise ValueError('frozen gate')
    monkeypatch.setattr(driver,'SCREEN',failure)
    with pytest.raises(ValueError,match='frozen gate'):screen([],dict(port=1),tmp_path,None,clock=lambda:0,spec={})
    assert base.campaign is original and not (tmp_path/'cuda_trace').exists()


def test_real_private_run_chain_does_not_recurse_and_restores_bindings(monkeypatch,tmp_path):
    import hashlib
    columns=driver.parent;cpu=columns.parent;base=cpu.base
    before=columns.configure,columns.screen,cpu.configure,cpu.screen,base.campaign
    module=tmp_path/'worker.py';module.write_text('fixture')
    binary=tmp_path/'bin/nsys';binary.parent.mkdir();binary.write_text('CPU fixture')
    digest=hashlib.sha256(module.read_bytes()).hexdigest()
    spec=dict(nsys_root=str(tmp_path),nsys_launcher_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        scheduler_module=str(module),value_columns_worker_module=str(module),
        value_columns_worker_module_sha256=digest,value_columns_bundle_sha256={module.name:digest})
    (tmp_path/'cuda_trace').mkdir()
    rows=[dict(selected_host_launches=1,selected_shapes=[((10,32,512),(4,32,4,512),2)]) for _ in range(6)]
    monkeypatch.setattr(columns,'witness',lambda *args:rows)
    monkeypatch.setattr(columns,'SCREEN',lambda *args,**kwargs:dict(scope='original',passed=True))
    monkeypatch.setattr(base.history,'post',lambda *args:dict(results=[dict(target_logits_delegates=True,
        assistant_logits_delegates=True,propose_delegates=True,tensor_outputs_copied_or_modified=False) for _ in range(6)]))
    monkeypatch.setattr(driver,'wait_for_exports',lambda folder:dict(CPU_fixture=True))
    def runtime(args,settings):
        return cpu.screen([],dict(port=1),tmp_path,None,clock=lambda:0,spec=settings)
    monkeypatch.setattr(cpu,'run',runtime)
    result=driver.run(None,spec)
    assert result['profiled_timing_is_diagnostic'] and result['passed']
    assert (columns.configure,columns.screen,cpu.configure,cpu.screen,base.campaign)==before
