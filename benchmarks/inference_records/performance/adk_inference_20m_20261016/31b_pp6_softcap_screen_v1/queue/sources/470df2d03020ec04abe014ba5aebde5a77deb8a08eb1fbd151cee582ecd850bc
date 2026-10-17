import copy
import io
import json

import pytest

import inference_adk_31b_pp6_softcap_screen as screen
from gpu_queue import UUIDS


def workers(enabled=False,hits=0):
    return [dict(uuid=u.removeprefix('GPU-'),rank=i,enabled=enabled,
                 worker_class='PP6SoftcapMirageWorker',eligible_layers=int(i==5),hits=hits if i==5 else 0)
            for i,u in enumerate(UUIDS)]


def test_selector_rejects_wrong_actual_mapping_or_unacknowledged_switch(monkeypatch):
    rows=workers();monkeypatch.setattr(screen,'post',lambda *a:dict(results=rows))
    assert screen.selector(1,False,UUIDS)==rows
    for mutation in ('uuid','rank','enabled','eligible_layers','worker_class'):
        changed=copy.deepcopy(rows)
        changed[0][mutation]={'uuid':rows[1]['uuid'],'rank':1,'enabled':True,
                              'eligible_layers':1,'worker_class':'Other'}[mutation]
        monkeypatch.setattr(screen,'post',lambda *a:dict(results=changed))
        with pytest.raises(ValueError):screen.selector(1,False,UUIDS)


def test_dispatch_rejects_captured_selector_native_hits_or_wrong_stage():
    before=workers();after=workers(True,128)
    assert sum(screen.dispatch(before,after,True).values())==128
    with pytest.raises(ValueError):screen.dispatch(before,workers(True),True)
    with pytest.raises(ValueError):screen.dispatch(before,workers(False,128),False)
    changed=copy.deepcopy(after);changed[0]['hits']=1
    with pytest.raises(ValueError):screen.dispatch(before,changed,True)
    before[5]['hits']=129
    with pytest.raises(ValueError):screen.dispatch(before,after,True)


@pytest.mark.parametrize('failure',[None,'logprobs','cached','preempted'])
def test_real_history_screen_retains_warmups_and_rejects_changed_work(tmp_path,monkeypatch,failure):
    data=dict(sessions=[dict(turns=[dict(prompt_token_ids=[i,t]) for t in range(3)]) for i in range(6)])
    path=tmp_path/'histories.json';path.write_text(json.dumps(data));state=dict(enabled=False,hits=0,calls=0)
    def post(port,route,payload):
        if route=='collective_rpc':
            state['enabled']=payload['args'][0]
            return dict(results=workers(state['enabled'],state['hits']))
        state['calls']+=1
        assert payload['temperature']==0 and payload['seed']==42 and payload['ignore_eos']
        assert payload['max_tokens']==payload['min_tokens']==128 and payload['logprobs']==5
        if state['enabled']:state['hits']+=128
        choice=dict(index=0,text='same',finish_reason='length',token_ids=[1]*128,
                    logprobs=dict(top_logprobs=[{str(i):float(i) for i in range(5)} for _ in range(128)]))
        if failure=='logprobs' and state['calls']==21:choice['logprobs']['top_logprobs'][0]['0']=.0006
        return dict(choices=[choice],usage=dict(prompt_tokens=2,completion_tokens=128,
                    prompt_tokens_details=dict(cached_tokens=int(failure=='cached' and state['enabled']))))
    monkeypatch.setattr(screen,'post',post)
    metric=f'vllm:num_preemptions_total{{engine="0"}} {int(failure=="preempted")}\n'.encode()
    monkeypatch.setattr(screen,'urlopen',lambda *a,**kw:io.BytesIO(metric))
    tick=iter(range(100));invoke=lambda:screen.screen([],dict(model='31b',port=1),tmp_path,None,
        clock=lambda:next(tick),spec=dict(data=str(path),serving_gpu_uuids=UUIDS))
    if failure:
        with pytest.raises(ValueError):invoke()
    else:
        result=invoke();assert result['paired_frozen_screen_passed'] and not result['full_quality_qualified']
        assert result['measured_responses']==54 and result['warmup_responses']==3
        assert state['calls']==57 and sum(result['device_counter_delta']['mirage'].values())==19*128
        assert not any(result['device_counter_delta']['native_before'].values())
        requests=[json.loads(l) for l in (tmp_path/'pp6_softcap_screen/requests.jsonl').open()]
        replies=[json.loads(l) for l in (tmp_path/'pp6_softcap_screen/responses.jsonl').open()]
        assert len(requests)==len(replies)==57 and sum(r['warmup'] for r in replies)==3


def test_contract_requires_full_baseline_before_candidate_admission(tmp_path,monkeypatch):
    audit=tmp_path/'CPU_fixture_only.json'
    record=dict(completed=True,full_corpus_complete=False,full_quality_qualified=False,
                unique_full_examples=309,one_global_inflight_request_verified=True,
                actual_canonical_six_UUID_mapping_verified=True,zero_preemptions=True)
    audit.write_text(json.dumps(record));observed=[]
    monkeypatch.setattr(screen.original,'contract',lambda s:observed.append(s['overrides']['vllm_extra_args']))
    spec=dict(overrides=dict(vllm_extra_args=['--seed','42','--worker-cls',screen.WORKER]),
              native_full_quality=str(audit),native_full_quality_sha256=screen.sha(audit))
    with pytest.raises(ValueError,match='complete independently'):screen.contract(spec)
    assert observed==[['--seed','42']] and '--worker-cls' in spec['overrides']['vllm_extra_args']
    spec['overrides']['vllm_extra_args'][-1]='OtherWorker'
    with pytest.raises(ValueError,match='CPU-checked'):screen.contract(spec)


def test_contract_binds_all_serving_flags_to_the_qualified_configuration(tmp_path,monkeypatch):
    monkeypatch.setattr(screen.original,'contract',lambda spec:None)
    data=dict(sessions=[dict(turns=[dict(prompt_token_ids=[i,t]) for t in range(3)]) for i in range(6)])
    histories=tmp_path/'histories.json';histories.write_text(json.dumps(data))
    baseline=dict(overrides=dict(port=1,vllm_extra_args=['--max-num-seqs','6','--seed','42']),
                  serving_gpu_uuids=UUIDS,data_sha256=screen.sha(histories),image_id='CPU_fixture_only')
    native_spec=tmp_path/'native_CPU_fixture_only.json';native_spec.write_text(json.dumps(baseline))
    audit=tmp_path/'audit_CPU_fixture_only.json'
    proof=dict(completed=True,full_corpus_complete=True,full_quality_qualified=True,unique_full_examples=1501,
               one_global_inflight_request_verified=True,actual_canonical_six_UUID_mapping_verified=True,
               zero_preemptions=True,source_sha256={str(native_spec):screen.sha(native_spec)})
    audit.write_text(json.dumps(proof));spec=copy.deepcopy(baseline)
    spec['overrides']['port']=2;spec['overrides']['vllm_extra_args']+=['--worker-cls',screen.WORKER]
    spec.update(native_full_quality=str(audit),native_full_quality_sha256=screen.sha(audit),
                native_full_spec=str(native_spec),data=str(histories),mirage=dict(bundle=str(tmp_path),files_sha256={}))
    assert screen.contract(spec)==data
    changed=copy.deepcopy(spec);changed['overrides']['vllm_extra_args'][1]='1'
    with pytest.raises(ValueError,match='complete qualified'):screen.contract(changed)
    baseline['overrides']['vllm_extra_args'][1]='1';native_spec.write_text(json.dumps(baseline))
    with pytest.raises(ValueError,match='not bound'):screen.contract(spec)


def test_cache_reuse_requires_original_native_contract_without_mutating_candidate(monkeypatch):
    spec=dict(compile_cache={'directory':'CPU_fixture'},overrides=dict(vllm_extra_args=['--seed','42','--worker-cls',screen.WORKER]),
              mirage=dict(bundle='/CPU_fixture'),serving_gpu_uuids=UUIDS)
    observed=[];prior=copy.deepcopy(spec)
    monkeypatch.setattr(screen,'contract',lambda s:None)
    def validate_native(s):
        assert s['overrides']['vllm_extra_args']==['--seed','42'] and s['compile_cache']==spec['compile_cache']
        observed.append('validated');return {'directory':'CPU_fixture_validated'}
    monkeypatch.setattr(screen.qualified_native,'contract',validate_native)
    monkeypatch.setattr(screen.native,'run',lambda args,spec,configure:observed.append('ready'))
    screen.run(None,spec)
    assert spec==prior and observed==['validated','ready']
