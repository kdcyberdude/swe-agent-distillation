"""Natural-stopping six-request canary; preserve all qualified B1 correct cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import inference_adk_31b_functional as original
import inference_adk_31b_request_pipeline_screen as pipeline
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import post,sha
from inference_quality import code_answer,datasets,numeric_answer,sandbox


CANARIES = original.CANARIES + [('gsm8k',[340])]


def contract(spec):
    cache=pipeline.contract(spec)
    audit=Path(spec['short_screen'])
    if sha(audit)!=spec['short_screen_sha256']:raise ValueError('Short pipeline audit changed')
    proof=json.loads(audit.read_text())
    if not proof['short_screen_passed'] or proof['conservative_gain']<1.1:
        raise ValueError('Require independently closed frozen-gate gain before natural canary')
    for name,digest in proof['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Short screen evidence changed')
    ref=spec['b1_reference']
    for name,digest in ref['sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Qualified B1 cache changed')
    manifest=json.loads(Path(ref['manifest']).read_text())
    if (not manifest['native_full_quality_qualified'] or manifest['original_cases']!=1501 or
            manifest['qualified_B1_correct_cases']!=1458 or
            manifest['source_sha256'].get(spec['native_full_quality'])!=spec['native_full_quality_sha256'] or
            any(manifest['source_sha256'].get(ref[k])!=ref['sha256'][ref[k]] for k in ('outputs','grades'))):
        raise ValueError('Require complete1458-correct B1 reference including GSM340')
    return cache


def screen(selected,config,directory,worker,*,clock,spec):
    began=clock();folder=directory/'request_pipeline_canary';folder.mkdir();lock=threading.Lock()
    data=datasets(spec)
    inputs={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines())}
    stock={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['b1_reference']['outputs']).read_text().splitlines())}
    scores={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,Path(spec['b1_reference']['grades']).read_text().splitlines())}
    losses=[];unstable=[];previous={};count=0
    (folder/'actual_workers.json').write_text(json.dumps(pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    metrics('before')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for repeat in range(2):
            for kind,indices in CANARIES:
                items=[]
                for index in indices:
                    payload=dict(model=config['model'],prompt=inputs[kind,index]['prompt_token_ids'],add_special_tokens=False,
                        temperature=0.,seed=42,max_tokens=original.CAPS[kind],return_token_ids=True)
                    item=dict(call=count+len(items)+1,repeat=repeat,dataset=kind,index=index,payload=payload)
                    items.append(item);requests.write(json.dumps(item)+'\n')
                requests.flush()
                def execute(item):
                    before=time.monotonic_ns();reply=post(config['port'],'v1/completions',item['payload'])
                    row=dict(call=item['call'],before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                    with lock:responses.write(json.dumps(row)+'\n');responses.flush()
                    return row
                with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(execute,items))
                count+=len(rows)
                for item,row in zip(items,rows,strict=True):
                    key=(kind,item['index']);choice=original.choices(row['reply'],[item['payload']['prompt']],original.CAPS[kind])[0]
                    exact=all(choice[k]==stock[key][k] for k in ('token_ids','text'))
                    if exact:passed=scores[key]
                    elif kind=='humaneval':passed=sandbox(code_answer(choice['text'],data[kind][key[1]]),data[kind][key[1]],spec['docker_image'])
                    else:
                        answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][key[1]]['answer'])
                    grade=dict(repeat=repeat,dataset=kind,index=key[1],native_B1_passed=scores[key],candidate_passed=bool(passed),
                        native_B1_tokens_and_text_identical=exact)
                    grades.write(json.dumps(grade)+'\n');grades.flush()
                    if scores[key] and not passed:losses.append(dict(dataset=kind,index=key[1]))
                    if repeat and any(choice[k]!=previous[key][k] for k in ('token_ids','text','finish_reason')):
                        unstable.append(dict(dataset=kind,index=key[1]))
                    previous[key]=choice
                metrics(f'repeat{repeat}-{kind}-{indices[0]}')
                if losses or unstable:break
            if losses or unstable:break
    metrics('after')
    steps=[json.loads(line) for line in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    useful=[r for r in steps if r['total_tokens']]
    isolated=bool(useful) and all(r['isolated'] and len(r['scheduled'])==1 and r['pipeline_batches']==7 for r in useful)
    result=dict(completed=True,promoted=False,short_canary_passed=count==26 and not losses and not unstable and isolated,
        completed_responses=count,native_correct_candidate_incorrect=losses,repeat_mismatches=unstable,
        actual_single_request_batches_verified=isolated,full_quality_qualified=False,sustained_50pct_qualified=False,
        valid_10minute_workload=False,ADK_actor_executed=False,measured_minutes=(clock()-began)/60,
        scope='Six independent HTTP requests through single-request native PP6 batches. Original twelve companion canaries '
            'plus newlycorrect GSM340, twice, original512/1024 natural caps/greedy42. Stop after first batch with loss '
            'or unstable repeat. Reference answers/tests remain host-side.26 responses cannot replace full1501/no-loss '
            'or real600s actor/50% qualification.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        pipeline.configure(benchmark,spec,cache,isolated=True)
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    pipeline.native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
