"""Matched long-history native PP6 serial/two-request/serial screen."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import inference_adk_31b_functional as original
import inference_adk_31b_b1_functional as b1
import inference_adk_31b_qualified_native_10m as qualified
import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched,post,sha


def contract(spec):
    cache=qualified.contract(spec);path=Path(spec['concurrency_canary'])
    if sha(path)!=spec['concurrency_canary_sha256']:raise ValueError('Native two-request canary changed')
    proof=json.loads(path.read_text())
    if not (proof['completed'] and proof['short_canary_passed'] and proof['completed_responses']==24 and
            proof['independent_HTTP_request_peak']==2 and proof['zero_preemptions'] and
            proof['actual_canonical_PP6_UUIDs_verified'] and not proof['native_B1_correct_candidate_incorrect'] and
            not proof['repeat_mismatches']):raise ValueError('Require independently closed native two-request canary')
    path=Path(spec['data'])
    if sha(path)!=spec['data_sha256']:raise ValueError('Original actor histories changed')
    data=json.loads(path.read_text())
    if len(data['sessions'])!=6 or any(len(s['turns'])!=3 or any(len(t['prompt_token_ids'])+128>32768 for t in s['turns']) for s in data['sessions']):
        raise ValueError('Preserve six original growing32K histories')
    return cache


def screen(selected,config,directory,worker,*,clock,spec):
    data=json.loads(Path(spec['data']).read_text());folder=directory/'concurrency_screen';folder.mkdir();lock=threading.Lock();began=clock();phases={}
    (folder/'actual_workers.json').write_text(json.dumps(b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')]
        if not keys or any(values[k]!=0 for k in keys):raise ValueError('Require zero actual preemptions')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for phase,parallel in [('serial_before',False),('concurrent2',True),('serial_after',False)]:
            metrics(phase+'_before');rows=[]
            def item(index,turn,warmup=False):
                prompt=data['sessions'][index]['turns'][turn]['prompt_token_ids']
                return dict(phase=phase,warmup=warmup,session=index,turn=turn,payload=dict(model=config['model'],prompt=prompt,
                    add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,
                    return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5))
            def execute(call):
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',call['payload'])
                row={k:v for k,v in call.items() if k!='payload'}|dict(before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                with lock:responses.write(json.dumps(row)+'\n');responses.flush()
                choice=original.choices(reply,[call['payload']['prompt']],128)[0];logs=choice['logprobs']['top_logprobs']
                if len(choice['token_ids'])!=128 or len(logs)!=128 or any(len(v)!=5 or any(not math.isfinite(x) for x in v.values()) for v in logs):
                    raise ValueError('Require fixed128/top5/uncached original history work')
                return row
            warmup=item(0,0,True);requests.write(json.dumps(warmup)+'\n');requests.flush();execute(warmup);start=clock()
            for turn in range(3):
                for first in range(0,6,2 if parallel else 1):
                    calls=[item(i,turn) for i in range(first,first+(2 if parallel else 1))]
                    for call in calls:requests.write(json.dumps(call)+'\n')
                    requests.flush()
                    if parallel:
                        with ThreadPoolExecutor(max_workers=2) as pool:rows+=list(pool.map(execute,calls))
                    else:rows+=list(map(execute,calls))
            elapsed=clock()-start;metrics(phase+'_after');phases[phase]=dict(responses=rows,wall_seconds=elapsed)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
    before,candidate,after=(phases[k] for k in ['serial_before','concurrent2','serial_after'])
    def identical(left,right):return matched(left,right) and all(a['reply']['choices'][0]['text']==b['reply']['choices'][0]['text'] and
        a['reply']['choices'][0]['finish_reason']==b['reply']['choices'][0]['finish_reason'] for a,b in zip(left,right,strict=True))
    passed=identical(before['responses'],candidate['responses']) and identical(before['responses'],after['responses'])
    result=dict(completed=True,promoted=False,paired_frozen_screen_passed=passed,conservative_concurrency_gain=
        min(before['wall_seconds'],after['wall_seconds'])/candidate['wall_seconds'] if passed else None,
        phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},measured_responses=54,warmup_responses=3,
        full_quality_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,measured_minutes=(clock()-began)/60,
        scope='Native scheduling only; originalPP6/QAT/BF16/engine42/.8/APCoff/canonical0-5/compileddefaults/32K. Same six real growinghistories×3turns×fixed128, serial/two independent requests/serial in oneengine. Exact token/text/finish/top5/5e-4/cache0/rawpreempt0 gates unchanged. This is aggregate independent-request throughput, not single-request latency, Mirage, full1501 quality or final600s actor throughput. No automatic fullfunctional admission.')
    (folder/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if not passed:raise ValueError('Native concurrency changed frozen history responses or logprobs')
    return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        qualified.configure(benchmark,spec['serving_gpu_uuids'],cache)
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
