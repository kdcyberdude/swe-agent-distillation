"""Bounded native cache-on/off control over unchanged real actor histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace

import inference_adk_campaign_10m as native
from inference_adk_request_screen import matched,post,sha


def compare(left,right):
    rows=[]
    for a,b in zip(left,right,strict=True):
        x,y=a['reply']['choices'][0],b['reply']['choices'][0]
        first=next((i for i,(u,v) in enumerate(zip(x['token_ids'],y['token_ids'],strict=True)) if u!=v),None)
        p,q=x['logprobs']['top_logprobs'],y['logprobs']['top_logprobs']
        rows.append(dict(session=a['session'],turn=a['turn'],first_token_difference=first,
            first_logprob_difference=next((i for i,(u,v) in enumerate(zip(p,q,strict=True))
                if u.keys()!=v.keys() or any(abs(u[k]-v[k])>.0005 for k in u.keys()&v.keys())),None),
            cached_tokens=[r['reply']['usage']['prompt_tokens_details']['cached_tokens'] for r in (a,b)]))
    return dict(passed=matched(left,right,cache=False),responses=rows)


def screen(selected,config,directory,worker,*,clock,spec,enabled):
    data=json.loads(Path(spec['data']).read_text());root=directory/'cache_screen';root.mkdir()
    phases={};began=clock();port=config['port']
    with (root/'requests.jsonl').open('w') as calls,(root/'responses.jsonl').open('w') as outputs:
        for phase in ('cold','warm'):
            if enabled and phase=='cold':post(port,'reset_prefix_cache?reset_running_requests=true')
            start=clock();rows=[]
            for turn in range(3):
                items=[]
                for index in range(6):
                    payload=dict(model=config['model'],prompt=data['sessions'][index]['turns'][turn]['prompt_token_ids'],
                        add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,
                        return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                    items.append(dict(session=index,turn=turn,payload=payload))
                for item in items:calls.write(json.dumps(dict(phase=phase,**item))+'\n')
                calls.flush()
                def execute(item):
                    before=time.monotonic_ns();reply=post(port,'v1/completions',item['payload'],item['session'])
                    if (len(reply['choices'])!=1 or len(reply['choices'][0].get('token_ids') or [])!=128
                            or reply['usage']['completion_tokens']!=128):raise ValueError('Incomplete fixed-work output')
                    if not enabled and reply['usage']['prompt_tokens_details']['cached_tokens']!=0:
                        raise ValueError('Uncached control reused prefix tokens')
                    return dict(session=item['session'],turn=item['turn'],before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                with ThreadPoolExecutor(max_workers=6) as pool:batch=list(pool.map(execute,items))
                for row in batch:outputs.write(json.dumps(dict(phase=phase,**row))+'\n')
                outputs.flush();rows+=batch
            phases[phase]=rows
            (root/f'{phase}.json').write_text(json.dumps(dict(wall_seconds=clock()-start,responses=rows),indent=2)+'\n')
    repeat=compare(phases['cold'],phases['warm'])
    (root/'repeat.json').write_text(json.dumps(repeat,indent=2)+'\n')
    summary=dict(diagnostic=True,ADK_actor_executed=False,valid_10minute_workload=False,
        measured_minutes=(clock()-began)/60,cache_enabled=enabled,repeat_passed=repeat['passed'])
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary


def run(args,spec):
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Frozen actor histories changed')
    if spec['overrides']['data_parallel']!=6:raise ValueError('Require original six sticky replicas')
    args.output.mkdir(parents=True,exist_ok=False);locations={}
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    for label,enabled in (('uncached',False),('cached',True)):
        config=json.loads(json.dumps(spec))
        if not enabled:config['overrides']['vllm_extra_args']+=['--no-enable-prefix-caching']
        def setup(benchmark):
            benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec,enabled=enabled)
            original=benchmark.docker_command
            def docker(*a,**kw):
                command=original(*a,**kw);i=command.index('--entrypoint');command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1'];return command
            benchmark.docker_command=docker
        output=args.output/label
        native.run(SimpleNamespace(spec=args.spec,output=output),config,configure=setup)
        locations[label]=Path(json.loads((output/'campaign_location.json').read_text())['directory'])/'cache_screen'
    phases={label:{phase:json.loads((path/f'{phase}.json').read_text())['responses'] for phase in ('cold','warm')}
        for label,path in locations.items()}
    tests={f'{label}_{phase}':compare(phases['uncached']['cold'],rows)
        for label,values in phases.items() for phase,rows in values.items()}
    result=dict(completed=True,passed=all(t['passed'] for t in tests.values()),tests=tests,
        scope='Native original BF16, same sticky GPUs, exact real prompts and fixed128 outputs. Cache correctness diagnostic only; no functional quality or Mirage speed claim.')
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise ValueError('Cache-on/off or repeat changed frozen model screen')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
