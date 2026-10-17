"""Short two-request PP6 canary against the fully qualified native B1 reference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import inference_adk_31b_functional as original
import inference_adk_31b_b1_functional as b1
import inference_adk_31b_qualified_native_10m as qualified
import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import post,sha
from inference_quality import code_answer,datasets,numeric_answer,sandbox


def contract(spec):
    if spec['independent_request_concurrency']!=2:raise ValueError('Screen exactly two independent requests')
    cache=qualified.contract(spec);reference=spec['b1_reference']
    for name,digest in reference['sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Qualified B1 reference changed')
    manifest=json.loads(Path(reference['manifest']).read_text())
    if (not manifest['completed'] or not manifest['native_full_quality_qualified'] or manifest['original_cases']!=1501 or
            manifest['qualified_B1_correct_cases']!=1458 or
            manifest['source_sha256'].get(spec['native_full_quality'])!=spec['native_full_quality_sha256'] or
            any(manifest['source_sha256'].get(reference[k])!=reference['sha256'][reference[k]] for k in ('outputs','grades'))):
        raise ValueError('Require the independently qualified B1 reference, including newly correct cases')
    return cache


def screen(selected,config,directory,worker,*,clock,spec):
    data=datasets(spec);inputs={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines())}
    stock={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['b1_reference']['outputs']).read_text().splitlines())}
    scores={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,Path(spec['b1_reference']['grades']).read_text().splitlines())}
    folder=directory/'concurrency_canary';folder.mkdir();began=clock();lock=threading.Lock();losses=[];unstable=[];previous={};count=0
    (folder/'actual_workers.json').write_text(json.dumps(b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')]
        if not keys or any(values[k]!=0 for k in keys):raise ValueError('Require zero actual request preemptions')
    metrics('before')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for repeat in range(2):
            for kind,indices in original.CANARIES:
                for start in range(0,len(indices),2):
                    items=[]
                    for index in indices[start:start+2]:
                        prompt=inputs[kind,index]['prompt_token_ids'];payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,
                            temperature=0.,seed=42,max_tokens=original.CAPS[kind],return_token_ids=True)
                        item=dict(call=count+len(items)+1,repeat=repeat,dataset=kind,index=index,payload=payload);items.append(item)
                        requests.write(json.dumps(item)+'\n')
                    requests.flush()
                    def execute(item):
                        before=time.monotonic_ns();reply=post(config['port'],'v1/completions',item['payload'])
                        row=dict(call=item['call'],before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                        with lock:responses.write(json.dumps(row)+'\n');responses.flush()
                        return row
                    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(execute,items))
                    count+=len(rows)
                    for item,row in zip(items,rows,strict=True):
                        kind,index=item['dataset'],item['index'];key=kind,index;choice=original.choices(row['reply'],[item['payload']['prompt']],original.CAPS[kind])[0];baseline=stock[key]
                        exact=choice['token_ids']==baseline['token_ids'] and choice['text']==baseline['text']
                        if exact:passed=scores[key]
                        elif kind=='humaneval':passed=sandbox(code_answer(choice['text'],data[kind][index]),data[kind][index],spec['docker_image'])
                        else:
                            answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
                        grade=dict(repeat=repeat,dataset=kind,index=index,native_B1_passed=scores[key],candidate_passed=bool(passed),native_B1_tokens_and_text_identical=exact)
                        grades.write(json.dumps(grade)+'\n');grades.flush()
                        if scores[key] and not passed:losses.append(dict(dataset=kind,index=index))
                        if repeat and any(choice[k]!=previous[key][k] for k in ('token_ids','text','finish_reason')):unstable.append(dict(dataset=kind,index=index))
                        previous[key]=choice
                    if losses or unstable:break
                if losses or unstable:break
            if losses or unstable:break
    metrics('after');passed=count==24 and not losses and not unstable
    result=dict(completed=True,promoted=False,full_quality_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        short_gate_passed=passed,independent_request_concurrency=2,completed_responses=count,native_correct_candidate_incorrect=losses,
        repeat_mismatches=unstable,measured_minutes=(clock()-began)/60,
        scope='Native PP6/original QAT/BF16/seed42/.8/APCoff/32K only; two independent HTTP requests, unchanged512/1024 natural caps/noLP. Original12 canaries repeated once, compared to independentlyqualified1458-correct B1 reference, not failedB6 policy. Stop first paired loss or unstable repeat. This is only a24response canary; no longhistory/full1501/speed/final600s/Mirage qualification.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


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
