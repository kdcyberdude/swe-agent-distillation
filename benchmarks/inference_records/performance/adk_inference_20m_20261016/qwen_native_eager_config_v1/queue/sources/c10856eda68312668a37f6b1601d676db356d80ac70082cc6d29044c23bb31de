"""Matched production-mode Qwen native/Mirage/native request screen."""
import argparse
import json
import math
from pathlib import Path
import re
import time
from types import SimpleNamespace
from urllib.request import urlopen

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_mirage_campaign_10m import configure as mirage_configure
from inference_adk_qwen_campaign_10m import verify_model
from inference_adk_request_screen import matched,post,sha
from inference_qwen import CHAT_TEMPLATE_KWARGS


POLICIES=[('greedy42',dict(temperature=0.,seed=42))]+[(f'sampled{seed}',dict(
    temperature=1.,top_p=.95,top_k=20,min_p=0.,presence_penalty=0.,repetition_penalty=1.,seed=seed)) for seed in (42,43)]


def metric_delta(before,after):
    def count(rows,name):return sum(v for k,v in rows.items() if k.startswith('vllm:'+name+'_total{'))
    if any(not any(k.startswith('vllm:'+name+'_total{') for k in rows) for rows in (before,after)
            for name in ('spec_decode_num_draft_tokens','spec_decode_num_accepted_tokens','num_preemptions')):
        raise ValueError('Missing required actual MTP/preemption counters')
    result={name:count(after,name)-count(before,name) for name in
        ('spec_decode_num_draft_tokens','spec_decode_num_accepted_tokens','num_preemptions')}
    positions={int(re.search(r'position="(\d+)"',key).group(1)) for key in after
        if key.startswith('vllm:spec_decode_num_accepted_tokens_per_pos_total{')}
    draft,accepted=result['spec_decode_num_draft_tokens'],result['spec_decode_num_accepted_tokens']
    if not (draft>0 and 0<=accepted<=draft and positions==set(range(4)) and result['num_preemptions']==0):
        raise ValueError('Require actual four-position MTP and zero preemptions')
    return dict(**result,positions=sorted(positions))


def compare(before,candidate,after):
    passed=matched(before['responses'],after['responses']) and matched(before['responses'],candidate['responses'])
    return dict(frozen_model_screen_passed=passed,
        conservative_gain=min(before['wall_seconds'],after['wall_seconds'])/candidate['wall_seconds'] if passed else None)


def screen(selected,config,directory,worker,*,clock,spec):
    data=json.loads(Path(spec['data']).read_text());root=directory/'matched_screen';root.mkdir();port=config['port']
    def metrics():
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:return parse_metrics(response.read().decode())
    def execute(index,turn,policy,label):
        prompt=data['sessions'][index]['turns'][turn]['prompt_token_ids']
        payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,max_tokens=128,min_tokens=128,
            ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5,**policy)
        requests.write(json.dumps(dict(policy=label,session=index,turn=turn,payload=payload))+'\n');requests.flush()
        before=time.monotonic_ns();reply=post(port,'v1/completions',payload)
        if (len(reply['choices'])!=1 or len(reply['choices'][0].get('token_ids') or [])!=128 or
                reply['usage']['completion_tokens']!=128 or reply['usage']['prompt_tokens']!=len(prompt)):
            raise ValueError('Incomplete or changed fixed-work request')
        logs=reply['choices'][0]['logprobs']['top_logprobs']
        if len(logs)!=128 or any(not math.isfinite(v) for step in logs for v in step.values()):raise ValueError('Incomplete or nonfinite logprobs')
        return dict(session=index,turn=turn,before_ns=before,after_ns=time.monotonic_ns(),reply=reply),payload
    with (root/'requests.jsonl').open('w') as requests,(root/'responses.jsonl').open('w') as outputs:
        row,_=execute(0,0,POLICIES[0][1],'warmup');outputs.write(json.dumps(dict(policy='warmup',**row))+'\n');outputs.flush()
        began=clock()
        for label,policy in POLICIES:
            post(port,'reset_prefix_cache?reset_running_requests=true');before=metrics();start=clock();rows=[]
            for turn in range(3):
                for index in range(6):
                    row,_=execute(index,turn,policy,label);rows.append(row)
                    outputs.write(json.dumps(dict(policy=label,**row))+'\n');outputs.flush()
            elapsed=clock()-start;after=metrics()
            mtp=metric_delta(before,after)
            (root/(label+'.json')).write_text(json.dumps(dict(responses=rows,wall_seconds=elapsed,mtp=mtp,
                metrics_before=before,metrics_after=after),indent=2)+'\n')
    summary=dict(diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,measured_minutes=(clock()-began)/60,
        scope='Production compilation/CUDA-graph defaults with original FP8/MTP4/xhigh/FP32SSM/BF16KV. Fixed128-token real actor-history replay; no full functional qualification.')
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary


def run(args,spec):
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Frozen xhigh histories changed')
    data=json.loads(Path(spec['data']).read_text())
    if (data['chat_template_kwargs']!=CHAT_TEMPLATE_KWARGS or len(data['sessions'])!=6 or
            any(len(s['turns'])!=3 or any(len(t['prompt_token_ids'])+128>32768 for t in s['turns']) for s in data['sessions'])):
        raise ValueError('Require the six complete original xhigh histories within32K')
    bundle=Path(spec['mirage']['bundle'])
    for name,digest in spec['mirage']['files_sha256'].items():
        if sha(bundle/name)!=digest:raise ValueError('Qualified production Mirage runtime changed')
    admission=Path(spec['prerequisite'])
    if sha(admission)!=spec['prerequisite_sha256'] or not json.loads(admission.read_text())['paired_frozen_screen_passed']:
        raise ValueError('Require successful matched eager integration first')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'model-preflight.json').write_text(json.dumps(verify_model(spec),indent=2)+'\n')
    if len(set(spec['phase_ports'].values()))!=3:raise ValueError('Require distinct startup ports')
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    phases={}
    for label in ('native_before','mirage','native_after'):
        settings=json.loads(json.dumps(spec));settings['overrides']['port']=spec['phase_ports'][label]
        flags=settings['overrides']['vllm_extra_args']
        if label!='mirage':
            i=flags.index('--worker-cls');del flags[i:i+2]
        def setup(benchmark):
            benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
            if label=='mirage':mirage_configure(benchmark,bundle)
            else:
                original=benchmark.docker_command
                def docker(*a,**kw):
                    command=original(*a,**kw);i=command.index('--entrypoint');command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1'];return command
                benchmark.docker_command=docker
        output=args.output/label;native.run(SimpleNamespace(spec=args.spec,output=output),settings,configure=setup)
        directory=Path(json.loads((output/'campaign_location.json').read_text())['directory'])
        phases[label]={name:json.loads((directory/'matched_screen'/(name+'.json')).read_text()) for name,_ in POLICIES}
    comparisons={name:compare(phases['native_before'][name],phases['mirage'][name],phases['native_after'][name]) for name,_ in POLICIES}
    result=dict(completed=True,paired_frozen_screen_passed=all(r['frozen_model_screen_passed'] for r in comparisons.values()),
        comparisons=comparisons,promoted=False,scope='Three separately captured production engines and identical54requests each; native brackets and candidate must match exacttokens/top5/logprob5e-4/cachework. Not full functional quality or an ADK10minute run.')
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['paired_frozen_screen_passed']:raise ValueError('Production matched screen changed frozen outputs or cache work')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
