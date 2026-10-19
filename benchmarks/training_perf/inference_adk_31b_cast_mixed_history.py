"""Frozen natural long-history gate for native mixed-request PP6 batches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import inference_adk_31b_natural_pipeline as base
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched,post,sha

PHASES=(('serial_before',False),('mixed6',True),('serial_after',False))


def configure(benchmark,spec,cache):
    base.policy.base.configure(benchmark,spec,cache,policy=base.policy.POLICY,extension=base.policy.EXTENSION)


def screen(selected,config,directory,worker,*,clock,spec):
    began=clock();prompts=base.histories(spec);folder=directory/'natural_pipeline';folder.mkdir();lock=threading.Lock();phases={}
    (folder/'actual_workers.json').write_text(json.dumps(base.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def observe(name):
        reply=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(reply,indent=2)+'\n')
        base.policy.verify_policy(reply['results']);base.partition.verify_placement(reply['results'],spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        preempt=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not preempt or any(v!=0 for v in preempt):raise ValueError('Require zero raw preemptions')
    observe('before')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for phase,parallel in PHASES:
            if clock()-began>=980:raise TimeoutError('Bounded natural-history phase admission expired')
            mode=directory/'request_pipeline_mode.tmp';mode.write_text(json.dumps(dict(phase=phase,isolated=False,token_budget=1024)))
            mode.replace(directory/'request_pipeline_mode.json');metrics(phase+'_before')
            def execute(index):
                payload=dict(model=config['model'],prompt=prompts[index],add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=2048,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                with lock:requests.write(json.dumps(dict(phase=phase,session=index,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                row=dict(phase=phase,session=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                with lock:responses.write(json.dumps(row)+'\n');responses.flush()
                choice=base.original.choices(reply,[prompts[index]],2048)[0]
                if not matched([row],[row]) or any(len(r)!=5 for r in choice['logprobs']['top_logprobs']):
                    raise ValueError('Invalid natural/cache/top5 response')
                return row
            start=clock()
            if parallel:
                with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(execute,range(6)))
            else:rows=list(map(execute,range(6)))
            end=clock();metrics(phase+'_after')
            phases[phase]=dict(start_monotonic=start,end_monotonic=end,wall_seconds=end-start,responses=rows)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
            if phase!='serial_before':base.frozen_match(phases['serial_before']['responses'],rows)
    observe('after')
    steps=list(map(json.loads,(directory/'request_pipeline_steps.jsonl').read_text().splitlines()))
    maximum=0
    for phase,parallel in PHASES:
        rows=[r for r in steps if r['phase']==phase and r['total_tokens']]
        if not rows or any(r['isolated'] or r['token_budget']!=1024 or not 0<r['total_tokens']<=1024 or
                r['total_tokens']!=sum(r['scheduled'].values()) or r['pipeline_batches']!=7 for r in rows):
            raise ValueError('Missing original native1K/seven-slot work')
        if parallel:
            maximum=max(len(r['scheduled']) for r in rows)
            if maximum<2:raise ValueError('No actual mixed-request batch occurred')
        elif any(len(r['scheduled'])!=1 for r in rows):raise ValueError('Serial control mixed requests')
    end=clock();base.wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    counts={k:[len(r['reply']['choices'][0]['token_ids']) for r in v['responses']] for k,v in phases.items()}
    result=dict(completed=True,budget_exhausted=False,promoted=False,frozen_natural_history_screen_passed=True,
        phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},generated_token_counts=counts,
        conservative_gain=min(phases[k]['wall_seconds'] for k in ('serial_before','serial_after'))/phases['mixed6']['wall_seconds'],
        maximum_actual_requests_per_model_batch=maximum,measured_responses=18,measured_minutes=(end-began)/60,
        full_quality_qualified=False,sustained_50pct_qualified=False,ADK_actor_executed=False,
        scope='Native serial/mixed6/serial replay of original six first-turn SWE histories, natural2048 cap/greedy42. '
              'Frozen token/text/finish/top5/logprob5e-4 gates unchanged. No padding or forced generation. '
              'A short gate and full-phase diagnostic, without excluded warmup or native closed-loop/task-quality/600s qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    proof=Path(spec['cast_batch_canary'])
    if sha(proof)!=spec['cast_batch_canary_sha256'] or not json.loads(proof.read_text())['short_batch_canary_qualified']:
        raise ValueError('Require the independently qualified changed-policy mixed-batch canary')
    # Reuse the already tested cold-model sampler, original observer and phase
    # readout in this private process. Restore every binding, including on error.
    old=base.configure,base.screen,base.PHASES
    base.configure,base.screen,base.PHASES=configure,screen,PHASES
    try:return base.run(args,spec)
    finally:base.configure,base.screen,base.PHASES=old


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
