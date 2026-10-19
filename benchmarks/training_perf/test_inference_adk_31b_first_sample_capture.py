import json
import threading

import pytest

import inference_adk_31b_first_sample_capture as driver


@pytest.mark.parametrize('changed',[False,True])
def test_original_frozen_gate_is_preserved_without_actor_admission(monkeypatch,tmp_path,changed):
    calls=[]; barrier=threading.Barrier(6)
    def reply(prompt,different=False):
        choice=dict(index=0,token_ids=[1],text='natural',finish_reason='stop',
            logprobs=dict(top_logprobs=[{str(i):float(i)+(0.0006 if different and i==0 else 0) for i in range(5)}]))
        return dict(choices=[choice],usage=dict(prompt_tokens=len(prompt),completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))
    reference=tmp_path/'reference.json'; prompts=[[i,2] for i in range(6)]
    reference.write_text(json.dumps(dict(responses=[dict(reply=reply(p)) for p in prompts])))
    monkeypatch.setattr(driver.history,'histories',lambda spec:prompts)
    def post(port,route,payload):
        assert route=='v1/completions' and payload['max_tokens']==2048 and payload['seed']==42 and payload['temperature']==0
        assert 'min_tokens' not in payload and 'ignore_eos' not in payload
        mode=json.loads((tmp_path/'request_pipeline_mode.json').read_text())
        if mode['isolated']: barrier.wait(timeout=5)
        calls.append(mode['phase'])
        return reply(payload['prompt'],changed and mode['isolated'])
    monkeypatch.setattr(driver.history,'post',post)
    result=driver.histories(dict(port=1,model='test'),tmp_path,dict(cache_pinned_frozen_reference=str(reference),
        cache_pinned_frozen_reference_sha256=driver.sha(reference)),clock=lambda:0)
    assert result['original_frozen_gate_passed'] is not changed and result['responses']==12
    assert len(calls)==12 and set(calls)=={'serial_before','isolated6'}
    assert len((tmp_path/'first_sample_probe/responses.jsonl').read_text().splitlines())==12


def test_failed_public_gate_never_installs_capture_or_runs_histories(monkeypatch,tmp_path):
    (tmp_path/'mtp_bootstrap').mkdir()
    monkeypatch.setattr(driver.mtp,'NATIVE_SCREEN',lambda *a,**k:dict(initialization_and_native_MTP_proof_passed=False))
    called=[]; monkeypatch.setattr(driver,'histories',lambda *a,**k:called.append(a))
    monkeypatch.setattr(driver.history,'post',lambda *a,**k:called.append(a))
    with pytest.raises(ValueError,match='public8'): driver.screen([],{},tmp_path,None,clock=lambda:0,spec={})
    assert not called


def test_bindings_restored_when_capture_fails(monkeypatch,tmp_path):
    module=tmp_path/'capture.py';module.write_text('CPU fixture')
    spec=dict(capture_worker_module=str(module),scheduler_module=str(tmp_path/'scheduler.py'),capture_worker_module_sha256=driver.sha(module))
    before=driver.mtp.configure,driver.mtp.screen
    def fail(*a):
        assert driver.mtp.configure is driver.configure and driver.mtp.screen is driver.screen
        raise RuntimeError('capture failure')
    monkeypatch.setattr(driver.mtp,'run',fail)
    with pytest.raises(RuntimeError): driver.run(None,spec)
    assert (driver.mtp.configure,driver.mtp.screen)==before


def test_changed_runtime_module_stops_before_model_start(monkeypatch,tmp_path):
    module=tmp_path/'capture.py';module.write_text('changed')
    called=[];monkeypatch.setattr(driver.mtp,'run',lambda *a:called.append(a))
    with pytest.raises(ValueError,match='module changed'):
        driver.run(None,dict(capture_worker_module=str(module),scheduler_module=str(tmp_path/'scheduler.py'),capture_worker_module_sha256='incorrect'))
    assert not called
