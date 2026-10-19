"""Natural B6 quality canary for cast-preserving native mixed-request batches."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_cast_policy_prefix as policy
import inference_adk_31b_functional as original
import inference_adk_31b_partition_screen as partition
import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import post
from inference_quality import code_answer, datasets, numeric_answer, sandbox

GROUPS = [('gsm8k', list(range(828,834))), ('gsm8k',[85,408,340]), ('humaneval',list(range(126,132)))]


def screen(selected,config,directory,worker,*,clock,spec):
    began=clock(); folder=directory/'cast_batch_canary'; folder.mkdir()
    read=lambda p:{(r['dataset'],r['index']):r for r in map(json.loads,Path(p).read_text().splitlines())}
    inputs=read(spec['reference_requests']); ref=spec['b1_reference']
    stock=read(ref['outputs']); scores=read(ref['grades']); data=datasets(spec)
    assert all(scores[kind,i]['passed'] for kind,indices in GROUPS for i in indices)
    mode=directory/'request_pipeline_mode.tmp'; mode.write_text(json.dumps(dict(phase='cast_native_B6',isolated=False,token_budget=1024)))
    mode.replace(directory/'request_pipeline_mode.json')
    owners=partition.original.pipeline.b1.actual_workers(spec['serving_gpu_uuids'])
    (folder/'actual_workers.json').write_text(json.dumps(owners,indent=2)+'\n')
    def observe(name):
        reply=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(reply,indent=2)+'\n')
        policy.verify_policy(reply['results']); partition.verify_placement(reply['results'],spec['pp_layer_partition'])
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response: raw=response.read().decode()
        values=parse_metrics(raw); (folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        preempt=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not preempt or any(v!=0 for v in preempt): raise ValueError('Require zero raw preemptions')
    observe('before'); count=0; losses=[]; unstable=[]; previous={}
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for repeat in range(2):
            for group,(kind,indices) in enumerate(GROUPS):
                prompts=[inputs[kind,i]['prompt_token_ids'] for i in indices]
                payload=dict(model=config['model'],prompt=prompts,add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=original.CAPS[kind],return_token_ids=True)
                call=repeat*len(GROUPS)+group+1
                requests.write(json.dumps(dict(call=call,repeat=repeat,dataset=kind,indices=indices,payload=payload))+'\n'); requests.flush()
                before=time.monotonic_ns(); reply=post(config['port'],'v1/completions',payload)
                responses.write(json.dumps(dict(call=call,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n'); responses.flush()
                choices=original.choices(reply,prompts,original.CAPS[kind]); count+=len(choices)
                for index,choice in zip(indices,choices,strict=True):
                    key=kind,index; exact=all(choice[k]==stock[key][k] for k in ('token_ids','text'))
                    if exact: passed=scores[key]['passed']
                    elif kind=='humaneval': passed=sandbox(code_answer(choice['text'],data[kind][index]),data[kind][index],spec['docker_image'])
                    else:
                        answer=numeric_answer(choice['text']); passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
                    grade=dict(call=call,repeat=repeat,dataset=kind,index=index,native_B1_passed=True,
                        candidate_passed=bool(passed),native_tokens_text_identical=exact)
                    grades.write(json.dumps(grade)+'\n'); grades.flush()
                    if not passed: losses.append(dict(dataset=kind,index=index))
                    if repeat and any(choice[k]!=previous[key][k] for k in ('token_ids','text','finish_reason')):
                        unstable.append(dict(dataset=kind,index=index))
                    previous[key]=choice
                if losses or unstable: break
            if losses or unstable: break
    observe('after')
    steps=[r for r in map(json.loads,(directory/'request_pipeline_steps.jsonl').read_text().splitlines()) if r['phase']=='cast_native_B6' and r['total_tokens']]
    if not steps or any(r['isolated'] or r['token_budget']!=1024 or not 0<r['total_tokens']<=1024 or r['pipeline_batches']!=7 for r in steps):
        raise ValueError('Missing native1K/seven-slot batch witness')
    maximum=max(len(r['scheduled']) for r in steps)
    if maximum<2: raise ValueError('No actual mixed-request model batch executed')
    end=clock(); tail=wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    result=dict(completed=True,budget_exhausted=False,promoted=False,short_batch_canary_passed=count==30 and not losses and not unstable,
        completed_responses=count,native_correct_candidate_incorrect=losses,repeat_mismatches=unstable,
        maximum_actual_requests_per_model_batch=maximum,measured_minutes=(end-began)/60,board_tail=tail,
        full_quality_qualified=False,sustained_50pct_qualified=False,ADK_actor_executed=False,
        scope='Original six math/code companions and three sensitive B1 cases, twice; natural512/1024 caps,greedy42. '
              'Cast-preserving native mixed-request1K scheduling; no new kernel/precision change. Stop after first '
              'dispatched batch with an original-correct loss or repeat mismatch. Labels/tests remain host-side. '
              'Old B6/default-compiler failures remain binding for that policy. This short changed-policy canary '
              'cannot establish frozen long-history numerical gates, full1501/no-loss, native task quality or600s MFU.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    cache=policy.base.contract(spec)
    def setup(benchmark):
        policy.base.configure(benchmark,spec,cache,policy=policy.POLICY,extension=policy.EXTENSION)
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    native.run(args,spec,configure=setup)
    run=Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    if not json.loads((run/'summary.json').read_text())['short_batch_canary_passed']:
        raise ValueError('Preserve rejected cast-policy mixed-batch canary; no successor')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--spec',required=True,type=Path); parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(); run(args,json.loads(args.spec.read_text()))
