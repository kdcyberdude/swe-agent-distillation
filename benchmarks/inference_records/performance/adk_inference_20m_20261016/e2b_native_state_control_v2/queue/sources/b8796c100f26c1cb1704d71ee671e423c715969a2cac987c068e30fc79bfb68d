"""Native E2B APC-off API quality against retained full stock generation."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import post,sha
from inference_quality import code_answer,datasets,numeric_answer,sandbox


def contract(spec):
    data=datasets(spec)
    if [(k,len(v)) for k,v in data.items()]!=[('gsm8k',1319),('humaneval',164),('retrieval',18)]:
        raise ValueError('Require the full unchanged1501-example corpus')
    for name,digest in spec['reference_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Retained stock reference changed: '+name)
    rows=[json.loads(line) for line in Path(spec['requests']).read_text().splitlines()]
    expected={(k,i) for k,items in data.items() for i in range(len(items))}
    if len(rows)!=len(expected) or {(r['dataset'],r['index']) for r in rows}!=expected:
        raise ValueError('Incomplete or duplicate full-corpus prompts')
    reference={}
    for replica in range(6):
        path=Path(spec['reference_generation'])/f'stock-gpu{replica}/outputs.jsonl'
        for line in path.open():
            row=json.loads(line);key=row['dataset'],row['index']
            if key in reference:raise ValueError('Duplicate stock output')
            reference[key]=row
    if reference.keys()!=expected:raise ValueError('Incomplete stock output')
    grades=[json.loads(line) for line in Path(spec['reference_grades']).read_text().splitlines()]
    if len(grades)!=len(expected) or {(r['dataset'],r['index']) for r in grades}!=expected:
        raise ValueError('Incomplete stock grades')
    native_scores={(r['dataset'],r['index']):r['passed'] for r in grades}
    if any(type(v) is not bool for v in native_scores.values()):raise ValueError('Invalid stock grade')
    flags=spec['overrides']['vllm_extra_args']
    if ('--no-enable-prefix-caching' not in flags or any(flag in flags for flag in
            ('--enable-prefix-caching','--kv-sharing-fast-prefill','--worker-cls')) or
            spec['overrides']['data_parallel']!=6 or spec['shards']!=17):
        raise ValueError('Require original native six replicas, APC off and fixed17-shard gate')
    if len(spec['serving_gpu_uuids'])!=6 or set(spec['serving_gpu_uuids'])!=set(native.UUIDS):
        raise ValueError('Require only physical GPUs0-5')
    return data,rows,reference,native_scores


def complete_result(expected,records,losses):
    covered={(r['dataset'],r['index']) for r in records}
    complete=len(records)==len(expected) and covered==expected
    return dict(full_corpus_complete=complete,paired_no_regression_on_full_corpus=complete and not losses,
        examples=len(records),native_correct_candidate_incorrect=losses,promoted=False,
        valid_10minute_workload=False,scope='Native scheduling/serving policy only. Retained stock full-corpus reference, original natural-stop caps and same physical GPU per example. Partial/canary success is not full qualification; no Mirage or timing gain claimed.')


def screen(selected,config,directory,worker,*,clock,spec):
    data,inputs,reference,native_scores=contract(spec);root=directory/'functional';root.mkdir()
    expected={(k,i) for k,items in data.items() for i in range(len(items))}
    records=[];losses=[];began=clock();port=config['port']
    def metrics():
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:return parse_metrics(response.read().decode())
    baseline=metrics()
    def execute(item):
        before=time.monotonic_ns();reply=post(port,'v1/completions',item['payload'],item['rank'])
        if len(reply['choices'])!=1 or not reply['choices'][0].get('token_ids'):
            raise ValueError('Missing functional response')
        if (reply['usage']['prompt_tokens']!=len(item['payload']['prompt']) or
                reply['usage']['completion_tokens']!=len(reply['choices'][0]['token_ids']) or
                reply['usage']['prompt_tokens_details']['cached_tokens']!=0):
            raise ValueError('Changed functional prompt/output/cache work')
        return dict(dataset=item['dataset'],index=item['index'],rank=item['rank'],reply=reply,
            before_ns=before,after_ns=time.monotonic_ns())
    with (root/'requests.jsonl').open('w') as calls,(root/'outputs.jsonl').open('w') as replies,(root/'outcomes.jsonl').open('w') as outcomes:
        for shard in range(spec['shards']):
            buckets={i:deque() for i in range(6)}
            for row in inputs:
                if row['index']%spec['shards']!=shard:continue
                physical=row['index']%6;rank=spec['serving_gpu_uuids'].index(native.UUIDS[physical])
                kind=row['dataset'];maximum=min(dict(gsm8k=512,humaneval=1024,retrieval=128)[kind],32768-len(row['prompt_token_ids']))
                if maximum<=0:raise ValueError('Original quality prompt exceeds32K')
                payload=dict(model=config['model'],prompt=row['prompt_token_ids'],add_special_tokens=False,
                    temperature=0.,seed=42,max_tokens=maximum,return_token_ids=True)
                buckets[rank].append(dict(dataset=kind,index=row['index'],rank=rank,payload=payload))
            while any(buckets.values()):
                batch=[values.popleft() for values in buckets.values() if values]
                for item in batch:calls.write(json.dumps(item)+'\n')
                calls.flush()
                with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(execute,batch))
                for row in rows:
                    replies.write(json.dumps(row)+'\n');replies.flush();records.append(row)
                    kind,index=row['dataset'],row['index'];task=data[kind][index];text=row['reply']['choices'][0]['text'];stock=reference[kind,index]
                    exact=row['reply']['choices'][0]['token_ids']==stock['token_ids']
                    native_passed=native_scores[kind,index]
                    if exact and text==stock['text']:passed=native_passed
                    elif kind=='humaneval':
                        passed=sandbox(code_answer(text,task),task,spec['docker_image'])
                    else:
                        answer=numeric_answer(text);passed=answer is not None and answer==numeric_answer(task['answer'])
                    outcomes.write(json.dumps(dict(dataset=kind,index=index,native_passed=native_passed,
                        candidate_passed=passed,token_identical=exact))+'\n');outcomes.flush()
                    if native_passed and not passed:losses.append(dict(dataset=kind,index=index))
                if losses:break
            (root/f'shard{shard:02d}.json').write_text(json.dumps(dict(shard=shard,**complete_result(expected,records,losses)),indent=2)+'\n')
            if losses:break
    final=metrics()
    def count(values):return sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))
    if any(not any(k.startswith('vllm:num_preemptions_total{') for k in values) for values in (baseline,final)) or count(final)!=count(baseline):
        raise ValueError('Missing preemption counter or preempted functional run')
    result=complete_result(expected,records,losses)
    result.update(measured_minutes=(clock()-began)/60,metrics_before=baseline,metrics_after=final,
        native_reference_generation=spec['reference_generation'],reference_sha256=spec['reference_sha256'])
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (directory/'summary.json').write_text(json.dumps({k:v for k,v in result.items() if not k.startswith('metrics_')},indent=2)+'\n')
    return result


def run(args,spec):
    contract(spec)
    prerequisite=Path(spec['prerequisite'])
    if sha(prerequisite)!=spec['prerequisite_sha256'] or not json.loads(prerequisite.read_text())['passed']:
        raise ValueError('Require successful original18-history serial/concurrent/repeat gate')
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);i=command.index('--entrypoint');command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1']
            i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    if not json.loads((directory/'functional/result.json').read_text())['paired_no_regression_on_full_corpus']:
        raise ValueError('Native E2B API policy lost a stock-correct example or full coverage is incomplete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
