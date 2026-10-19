from collections import Counter
import io
import json
import threading
from types import SimpleNamespace

import pytest

import inference_adk_31b_request_pipeline_canary as canary


@pytest.mark.parametrize('fault',[None,'loss','unstable','cache','preemption'])
def test_natural_canary_preserves_caps_reference_holdout_and_new_correct_case(tmp_path,monkeypatch,fault):
    keys=[(kind,i) for kind,indices in canary.CANARIES for i in indices]
    paths={name:tmp_path/(name+'.jsonl') for name in ['inputs','outputs','grades']}
    paths['inputs'].write_text(''.join(json.dumps(dict(dataset=k,index=i,prompt_token_ids=[int(k=='humaneval'),i]))+'\n' for k,i in keys))
    paths['outputs'].write_text(''.join(json.dumps(dict(dataset=k,index=i,token_ids=[1],text='42',finish_reason='stop'))+'\n' for k,i in keys))
    paths['grades'].write_text(''.join(json.dumps(dict(dataset=k,index=i,passed=True))+'\n' for k,i in keys))
    spec=dict(reference_requests=str(paths['inputs']),b1_reference=dict(outputs=str(paths['outputs']),grades=str(paths['grades'])),
        serving_gpu_uuids=[],docker_image='CPU fixture')
    monkeypatch.setattr(canary,'datasets',lambda _: {k:{i:dict(answer='42') for kind,i in keys if kind==k} for k in ['gsm8k','humaneval']})
    monkeypatch.setattr(canary.pipeline.b1,'actual_workers',lambda _:[])
    monkeypatch.setattr(canary,'urlopen',lambda *a,**kw:io.BytesIO(('vllm:num_preemptions_total{engine="0"} '+str(int(fault=='preemption'))+'\n').encode()))
    lock=threading.Lock();seen=Counter()
    def post(port,route,payload):
        assert payload['temperature']==0 and payload['seed']==42 and payload['max_tokens']==(1024 if payload['prompt'][0] else 512)
        assert 'ignore_eos' not in payload and 'min_tokens' not in payload and 'answer' not in payload
        kind='humaneval' if payload['prompt'][0] else 'gsm8k';index=payload['prompt'][1]
        with lock:seen[kind,index]+=1;repeat=seen[kind,index]-1
        lost=fault=='loss' and (kind,index)==('gsm8k',831)
        unstable=fault=='unstable' and repeat and (kind,index)==('gsm8k',831)
        choice=dict(index=0,token_ids=[2 if lost or unstable else 1],text='0' if lost else '42',finish_reason='stop')
        with lock:
            with (tmp_path/'request_pipeline_steps.jsonl').open('a') as f:
                f.write(json.dumps(dict(isolated=True,total_tokens=1,scheduled=dict(request=1),pipeline_batches=7))+'\n')
        return dict(choices=[choice],usage=dict(prompt_tokens=2,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
    monkeypatch.setattr(canary,'post',post);tick=iter(range(100))
    invoke=lambda:canary.screen([],dict(port=1,model='31b'),tmp_path,None,clock=lambda:next(tick),spec=spec)
    if fault in ['cache','preemption']:
        with pytest.raises(ValueError):invoke()
    else:
        result=invoke()
        assert result['short_canary_passed']==(fault is None)
        assert not result['full_quality_qualified'] and not result['sustained_50pct_qualified']
        if fault is None:assert result['completed_responses']==26 and seen['gsm8k',340]==2
        elif fault=='loss':assert result['completed_responses']==6 and not seen['gsm8k',340]
        else:assert result['repeat_mismatches']==[dict(dataset='gsm8k',index=831)]


@pytest.mark.parametrize('isolated',[False,True])
def test_shared_launcher_preserves_flags_and_explicit_initial_mode(tmp_path,isolated):
    flags=['--seed','42'];uuids=['GPU-'+str(i) for i in range(6)]
    benchmark=SimpleNamespace(normalize=lambda c,p:dict(vllm_extra_args=flags),
        docker_command=lambda *a:['docker','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5','--entrypoint','python3'])
    spec=dict(serving_gpu_uuids=uuids,scheduler_module='/private/bundle/inference_31b_request_pipeline.py')
    canary.pipeline.configure(benchmark,spec,None,isolated=isolated)
    config=benchmark.normalize({},None);command=benchmark.docker_command(config,None,tmp_path,'CPU_NO_ENGINE')
    assert flags==['--seed','42'] and config['vllm_extra_args'][:-2]==flags
    assert '/private/bundle:/request_pipeline:ro' in command and 'CUDA_VISIBLE_DEVICES='+','.join(uuids) in command
    assert json.loads((tmp_path/'request_pipeline_mode.json').read_text())==dict(phase='startup',isolated=isolated)
