"""Bounded native request-concurrency and CUDA-profile screens, outside ADK."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen

import inference_adk_campaign as native


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def post(port,path,payload=None,rank=None):
    headers={'Content-Type':'application/json'}
    if rank is not None:headers['X-data-parallel-rank']=str(rank)
    request=Request(f'http://127.0.0.1:{port}/{path}',data=json.dumps(payload).encode() if payload is not None else b'',headers=headers)
    with urlopen(request,timeout=180) as response:
        body=response.read()
        return json.loads(body) if body else None


def matched(left,right,cache=True):
    if len(left)!=len(right):return False
    for a,b in zip(left,right,strict=True):
        x,y=a['reply']['choices'][0],b['reply']['choices'][0]
        if not x.get('token_ids') or x['token_ids']!=y.get('token_ids'):return False
        if cache and a['reply']['usage']['prompt_tokens_details']['cached_tokens']!=b['reply']['usage']['prompt_tokens_details']['cached_tokens']:return False
        p,q=x['logprobs']['top_logprobs'],y['logprobs']['top_logprobs']
        if len(p)!=len(x['token_ids']) or len(q)!=len(y['token_ids']):return False
        for u,v in zip(p,q,strict=True):
            if u.keys()!=v.keys() or any(not abs(u[k]-v[k])<=.0005 for k in u):return False
    return True


def screen(selected,config,directory,worker,*,clock,spec):
    data=json.loads(Path(spec['data']).read_text());root=directory/'request_screen';root.mkdir()
    began=clock();port=config['port'];results={};timings={}
    with (root/'requests.jsonl').open('w') as calls,(root/'responses.jsonl').open('w') as replies:
        def one(index,turn):
            prompt=data['sessions'][index]['turns'][turn]['prompt_token_ids']
            payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
            return dict(session=index,turn=turn,payload=payload)
        def execute(item):
            before=time.monotonic_ns();reply=post(port,'v1/completions',item['payload'],item['session'] if config.get('data_parallel',1)>1 else None)
            if len(reply['choices'])!=1 or len(reply['choices'][0].get('token_ids') or [])!=128 or reply['usage']['completion_tokens']!=128:
                raise ValueError('Require complete fixed-work replies')
            return dict(session=item['session'],turn=item['turn'],before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
        if spec['screen']=='concurrency':
            for phase,parallel,reset in [('serial_before',False,True),('parallel_cold',True,True),('serial_after',False,True),('parallel_warm',True,False)]:
                if reset:post(port,'reset_prefix_cache?reset_running_requests=true')
                rows=[];start=clock()
                for turn in range(3):
                    items=[one(i,turn) for i in range(6)]
                    for item in items:calls.write(json.dumps(dict(phase=phase,**item))+'\n')
                    calls.flush()
                    if parallel:
                        with ThreadPoolExecutor(max_workers=6) as pool:out=list(pool.map(execute,items))
                    else:out=list(map(execute,items))
                    for row in out:replies.write(json.dumps(dict(phase=phase,**row))+'\n')
                    replies.flush();rows+=out
                results[phase]=rows;timings[phase]=clock()-start
                (root/f'{phase}.json').write_text(json.dumps(dict(wall_seconds=timings[phase],responses=rows),indent=2)+'\n')
            passed=matched(results['serial_before'],results['parallel_cold']) and matched(results['serial_before'],results['serial_after']) and matched(results['serial_before'],results['parallel_warm'],cache=False)
            comparison=dict(passed=passed,phase_wall_seconds=timings,
                conservative_concurrency_gain=min(timings['serial_before'],timings['serial_after'])/timings['parallel_cold'] if passed else None,
                scope='Same six independent sessions, original sticky native replicas, same fixed128-token work and cache-matched cold phases. Warm repeated-history phase is separate; no Mirage or single-request latency credit. Not closed-loop tool quality.')
            (root/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
            if not passed:raise ValueError('Concurrency/prefix screen changed frozen replies or matched cache work')
        elif spec['screen']=='profile':
            item=one(0,0);calls.write(json.dumps(dict(phase='warmup',**item))+'\n');calls.flush();execute(item)
            post(port,'reset_prefix_cache?reset_running_requests=true');post(port,'start_profile')
            try:
                for index in (0,5):
                    item=one(index,0);calls.write(json.dumps(dict(phase='profile',**item))+'\n');calls.flush()
                    replies.write(json.dumps(execute(item))+'\n');replies.flush()
            finally:post(port,'stop_profile')
        else:raise ValueError('Unknown bounded screen')
    summary=dict(diagnostic=True,valid_20minute_workload=False,ADK_actor_executed=False,measured_minutes=(clock()-began)/60,
        scope='Bounded native request screen only; no20minute performance or functional quality promotion.')
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary


def run(args,spec):
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Frozen actor histories changed')
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,spec=spec,**kw)
        original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);index=command.index('--entrypoint');command[index:index]=['-e','VLLM_SERVER_DEV_MODE=1'];return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
