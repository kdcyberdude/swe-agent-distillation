"""Native PP6 B1 policy: repeated real histories, original canaries, full corpus."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

import inference_adk_31b_functional as original
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched,post,sha
from inference_quality import code_answer,numeric_answer,sandbox


def actual_workers(uuids):
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'],text=True,timeout=10)
    rows=[]
    for line in raw.splitlines():
        uuid,pid,name=[v.strip() for v in line.split(',')]
        if uuid not in uuids:continue
        rank=uuids.index(uuid)
        if name!='VLLM::Worker_PP'+str(rank):raise ValueError('Actual native PP6 worker mapping differs')
        rows.append(dict(rank=rank,uuid=uuid,pid=int(pid),name=name))
    if len(rows)!=6 or {r['rank'] for r in rows}!=set(range(6)):
        raise ValueError('Require all six actual native PP6 GPU owners')
    return rows


def qualified(expected,records,history_passed,canary_passed):
    result=original.complete_result(expected,records)
    result['full_quality_qualified'] &= history_passed and canary_passed
    return result


def histories(config,directory,spec):
    data=json.loads(Path(spec['data']).read_text());folder=directory/'history_screen';folder.mkdir()
    phases={name:[] for name in ('before','after')};calls=0
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for phase in ('warmup','before','after'):
            selected=[(0,0)] if phase=='warmup' else [(i,t) for t in range(3) for i in range(6)]
            began=time.monotonic()
            for i,t in selected:
                prompt=data['sessions'][i]['turns'][t]['prompt_token_ids'];calls+=1
                payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                requests.write(json.dumps(dict(call=calls,phase=phase,session=i,turn=t,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                row=dict(call=calls,phase=phase,session=i,turn=t,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                responses.write(json.dumps(row)+'\n');responses.flush();choice=original.choices(reply,[prompt],128)[0]
                logs=choice['logprobs']['top_logprobs']
                if len(choice['token_ids'])!=128 or len(logs)!=128 or any(len(v)!=5 or any(not math.isfinite(x) for x in v.values()) for v in logs):
                    raise ValueError('Require complete original128-token/top5 history work')
                if phase!='warmup':phases[phase].append(row)
            (folder/(phase+'.json')).write_text(json.dumps(dict(responses=phases.get(phase,[]),wall_seconds=time.monotonic()-began),indent=2)+'\n')
    passed=matched(phases['before'],phases['after']) and all(a['reply']['choices'][0]['text']==b['reply']['choices'][0]['text'] and
        a['reply']['choices'][0]['finish_reason']==b['reply']['choices'][0]['finish_reason'] for a,b in zip(phases['before'],phases['after'],strict=True))
    result=dict(completed=True,passed=passed,responses=calls,compared_pairs=18,promoted=False,
        scope='Same nativePP6 engine and original six real histories/three growing turns, fixed128greedy42/top5/5e-4/cache0. Warmup response retained. Native repeatability screen only; no speed or functional promotion.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');return passed


def screen(selected,config,directory,worker,*,clock,spec,context):
    data,inputs,stock,scores=context;bykey={(r['dataset'],r['index']):r for r in inputs};expected=set(bykey)
    folder=directory/'functional';folder.mkdir();began=clock();records={};memo={};calls=0
    (directory/'actual_workers_before.json').write_text(json.dumps(actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')]
        if not keys or any(values[k]!=0 for k in keys):raise ValueError('Missing counter or preempted B1 policy')
    metrics('before');history_passed=histories(config,directory,spec);metrics('after_history')
    canary_passed=False;canaries={};mismatches=[];canary_losses=[]
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'outcomes.jsonl').open('w') as outcomes:
        def execute(kind,index,phase):
            nonlocal calls
            if clock()-began>6600:raise TimeoutError('Bounded B1 functional run; partial records retained')
            prompt=bykey[kind,index]['prompt_token_ids'];calls+=1
            payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                max_tokens=original.CAPS[kind],return_token_ids=True)
            requests.write(json.dumps(dict(call=calls,phase=phase,dataset=kind,index=index,payload=payload))+'\n');requests.flush()
            before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
            responses.write(json.dumps(dict(call=calls,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n');responses.flush()
            choice=original.choices(reply,[prompt],original.CAPS[kind])[0];old=stock[kind,index];exact=choice['token_ids']==old['token_ids'];task=data[kind][index]
            if exact and choice['text']==old['text']:passed=scores[kind,index]
            elif kind=='humaneval':
                code=code_answer(choice['text'],task);identity=index,code
                if identity not in memo:memo[identity]=sandbox(code,task,spec['docker_image'])
                passed=memo[identity]
            else:
                answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(task['answer'])
            row=dict(phase=phase,dataset=kind,index=index,source_call=calls,choice=choice,native_passed=scores[kind,index],
                passed=bool(passed),original_tokens_identical=exact)
            outcomes.write(json.dumps(row)+'\n');outcomes.flush();return row
        if history_passed:
            canary_passed=True
            for repeat in range(2):
                for kind,indices in original.CANARIES:
                    for index in indices:
                        row=execute(kind,index,f'canary{repeat}');key=kind,index
                        if row['native_passed'] and not row['passed']:
                            canary_losses.append(dict(dataset=kind,index=index));canary_passed=False
                        if repeat and (row['choice']['token_ids']!=canaries[key]['choice']['token_ids'] or row['choice']['text']!=canaries[key]['choice']['text']):
                            mismatches.append(dict(dataset=kind,index=index));canary_passed=False
                        canaries[key]=row
                        if not canary_passed:break
                    if not canary_passed:break
                if not canary_passed:break
        metrics('after_canary')
        if canary_passed:
            for key,row in canaries.items():
                reused=dict(row,phase='full',reused_from='canary1');records[key]=reused;outcomes.write(json.dumps(reused)+'\n')
            outcomes.flush()
            # Co-prime17-way order reaches both long retrieval and code early.
            for shard in range(17):
                for kind,items in data.items():
                    for index in range(len(items)):
                        key=kind,index
                        if index%17!=shard or key in records:continue
                        row=execute(kind,index,'full');records[key]=row
                        (folder/'partial.json').write_text(json.dumps(qualified(expected,records,history_passed,canary_passed),indent=2)+'\n')
                        if row['native_passed'] and not row['passed']:break
                    if any(r['native_passed'] and not r['passed'] for r in records.values()):break
                if any(r['native_passed'] and not r['passed'] for r in records.values()):break
    metrics('after');result=qualified(expected,records,history_passed,canary_passed)
    result.update(completed=True,history_passed=history_passed,canary_passed=canary_passed,
        canary_repeat_mismatches=mismatches,canary_native_correct_candidate_incorrect=canary_losses,
        measured_minutes=(clock()-began)/60,HTTP_calls=calls,reused_canary_full_rows=len(canaries) if canary_passed else 0,
        scope='NativeoriginalPP6/engine42/BF16/QAT/canonicalGPUs/.8/APCoff only. Exactlyone request in flight for full1501 originals, unchanged greedy42/caps512/1024/128/no-loss criterion. OriginalB6 reference retained; failedB6 serving policy remainsrejected. Repeated real-history gate and24B1 originalcompanion canaries mustpass before expensive remainder. Predeterminedcanary1 rows reused once. Failfirstloss, preservepartial. NoMirage/changedarithmetic/speed/final600s/fullpersistentmegakernel promotion.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    context=original.contract(spec);path=Path(spec['data'])
    if sha(path)!=spec['data_sha256']:raise ValueError('Original real actor histories changed')
    data=json.loads(path.read_text())
    if len(data['sessions'])!=6 or any(len(s['turns'])!=3 or any(len(t['prompt_token_ids'])+128>32768 for t in s['turns']) for s in data['sessions']):
        raise ValueError('Require original six growing32K actor histories')
    prior=Path(spec['serving_canary'])
    if sha(prior)!=spec['serving_canary_sha256'] or not json.loads(prior.read_text())['canary_passed']:
        raise ValueError('Require original closed B1 native PP6 known-case canary')
    original.reference_screen.screen=lambda *a,**kw:screen(*a,**kw,context=context)
    original.reference_screen.run(args,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
