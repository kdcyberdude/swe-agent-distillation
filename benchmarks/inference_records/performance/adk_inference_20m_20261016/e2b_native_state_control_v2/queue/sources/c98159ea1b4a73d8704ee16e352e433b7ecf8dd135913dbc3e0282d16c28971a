"""Isolate API batch shape at the retained E2B quality failure and its companions."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_campaign_10m as native
from inference_adk_e2b_functional import contract
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched,post
from inference_quality import numeric_answer


def choices(reply,prompts):
    rows=reply['choices'];usage=reply['usage']
    if (len(rows)!=len(prompts) or {r['index'] for r in rows}!=set(range(len(prompts))) or
            usage['prompt_tokens']!=sum(map(len,prompts)) or
            usage['completion_tokens']!=sum(len(r.get('token_ids') or []) for r in rows) or
            usage['prompt_tokens_details']['cached_tokens']!=0):raise ValueError('Incomplete or changed batch work')
    rows=sorted(rows,key=lambda r:r['index'])
    if any(not r.get('token_ids') or len(r['token_ids'])>512 or r['finish_reason'] not in ('stop','length') for r in rows):
        raise ValueError('Invalid original natural-stop response')
    return rows


def screen(selected,config,directory,worker,*,clock,spec,context):
    data,inputs,reference,scores=context
    original=[r for r in inputs if r['dataset']=='gsm8k' and r['index']%6==0];position=next(i for i,r in enumerate(original) if r['index']==408)
    batch=original[position//6*6:position//6*6+6]
    if [r['index'] for r in batch]!=[396,402,408,414,420,426]:raise ValueError('Original offline companion batch changed')
    root=directory/'batch_control';root.mkdir();port=config['port'];rank=spec['serving_gpu_uuids'].index(native.UUIDS[0]);phases={};began=clock()
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(root/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n');return values
    before=metrics('before')
    with (root/'requests.jsonl').open('w') as requests,(root/'responses.jsonl').open('w') as responses,(root/'grades.jsonl').open('w') as grades:
        for phase,batched in [('serial_before',False),('batch_first',True),('serial_after',False),('batch_repeat',True)]:
            rows=[]
            for group in ([batch] if batched else [[item] for item in batch]):
                prompts=[r['prompt_token_ids'] for r in group]
                payload=dict(model=config['model'],prompt=prompts if batched else prompts[0],add_special_tokens=False,
                    temperature=0.,seed=42,max_tokens=512,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                requests.write(json.dumps(dict(phase=phase,indices=[r['index'] for r in group],rank=rank,payload=payload))+'\n');requests.flush()
                reply=post(port,'v1/completions',payload,rank);responses.write(json.dumps(dict(phase=phase,indices=[r['index'] for r in group],rank=rank,reply=reply))+'\n');responses.flush()
                for item,choice in zip(group,choices(reply,prompts),strict=True):
                    index=item['index'];answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data['gsm8k'][index]['answer'])
                    grade=dict(phase=phase,dataset='gsm8k',index=index,native_passed=scores['gsm8k',index],candidate_passed=passed,
                        token_identical_to_original_offline=choice['token_ids']==reference['gsm8k',index]['token_ids'])
                    grades.write(json.dumps(grade)+'\n');grades.flush();rows.append(dict(index=index,choice=choice,grade=grade))
            phases[phase]=rows
    after=metrics('after')
    def count(values):
        if not any(k.startswith('vllm:num_preemptions_total{') for k in values):raise ValueError('Missing preemption counter')
        return sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))
    if count(after)!=count(before):raise ValueError('Preempted native batch diagnostic')
    def identical(a,b):return matched([dict(reply=dict(choices=[r['choice']])) for r in phases[a]],[dict(reply=dict(choices=[r['choice']])) for r in phases[b]],cache=False)
    result=dict(completed=True,promoted=False,full_corpus_complete=False,full_quality_qualified=False,diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,
        measured_minutes=(clock()-began)/60,original_batch_indices=[r['index'] for r in batch],physical_gpu=0,serving_rank=rank,
        serial_repeats_match=identical('serial_before','serial_after'),batch_repeats_match=identical('batch_first','batch_repeat'),serial_vs_batch_match=identical('serial_before','batch_first'),
        phases={name:[r['grade'] for r in rows] for name,rows in phases.items()},
        scope='Six original offline companions containing failedGSM8K408, unchanged512natural-stop greedy42 originalBF16/APCoff/32K, APIserial-vs-batched in SAME loadedengine at original0.8memory and samephysicalGPU0. Original full1501reference/hash/grades retained; no gold answers in HTTP. Differences isolate batch shape conditional on this serving policy, not memory versus oldfreshengine. Partial six-case result cannot qualify scheduling, functional quality, Mirage or speed.')
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    context=contract(spec)
    if spec['overrides']['gpu_memory_utilization']!=.8:raise ValueError('Use original offline memory fraction')
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec,context=context)
        original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);i=command.index('--entrypoint');command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1']
            i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
