"""Original PP6 API quality against retained full stock outputs; no new arithmetic."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_reference_screen as reference_screen
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import post,sha
from inference_quality import code_answer,datasets,numeric_answer,sandbox

CAPS=dict(gsm8k=512,humaneval=1024,retrieval=128)
CANARIES=[('gsm8k',list(range(828,834))),('humaneval',list(range(126,132)))]


def contract(spec):
    reference_screen.contract(spec)
    for name,digest in spec['reference_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Original full quality evidence changed')
    data=datasets(spec)
    if [(k,len(v)) for k,v in data.items()]!=[('gsm8k',1319),('humaneval',164),('retrieval',18)]:
        raise ValueError('Require the complete unchanged1501-example corpus')
    rows=[json.loads(l) for l in Path(spec['reference_requests']).open()]
    original=[json.loads(l) for l in Path(spec['reference_outputs']).open()]
    stock={(r['dataset'],r['index']):r for r in original}
    grades=[json.loads(l) for l in Path(spec['reference_grades']).open()]
    expected={(k,i) for k,items in data.items() for i in range(len(items))}
    if (len(rows)!=1501 or len(original)!=1501 or {(r['dataset'],r['index']) for r in rows}!=expected or stock.keys()!=expected or
            len(grades)!=1501 or {(r['dataset'],r['index']) for r in grades}!=expected or
            any(type(r['passed']) is not bool for r in grades)):
        raise ValueError('Missing or duplicate original reference coverage')
    if any(not r['prompt_token_ids'] or len(r['prompt_token_ids'])+CAPS[r['dataset']]>32768 for r in rows):
        raise ValueError('Original prompt and natural cap must fit32K')
    return data,rows,stock,{(r['dataset'],r['index']):r['passed'] for r in grades}


def choices(reply,prompts,cap):
    rows=reply['choices'];usage=reply['usage']
    if (len(rows)!=len(prompts) or {r['index'] for r in rows}!=set(range(len(prompts))) or
            usage['prompt_tokens']!=sum(map(len,prompts)) or
            usage['completion_tokens']!=sum(len(r.get('token_ids') or []) for r in rows) or
            usage['prompt_tokens_details']['cached_tokens']!=0):raise ValueError('Changed or incomplete batch work')
    rows=sorted(rows,key=lambda r:r['index'])
    if any(not r.get('token_ids') or len(r['token_ids'])>cap or r['finish_reason'] not in ('stop','length') for r in rows):
        raise ValueError('Incomplete original natural-stop response')
    return rows


def complete_result(expected,records):
    losses=[dict(dataset=k,index=i) for (k,i),r in records.items() if r['native_passed'] and not r['passed']]
    complete=records.keys()==expected
    return dict(full_corpus_complete=complete,full_quality_qualified=complete and not losses,
        native_correct_candidate_incorrect=losses,unique_full_examples=len(records),promoted=False,
        valid_10minute_workload=False,ADK_actor_executed=False)


def screen(selected,config,directory,worker,*,clock,spec,context):
    data,inputs,stock,native_scores=context;bykey={(r['dataset'],r['index']):r for r in inputs};expected=set(bykey)
    root=directory/'functional';root.mkdir();port=config['port'];began=clock();records={};memo={};calls=0
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(root/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')]
        if not keys or sum(values[k] for k in keys)!=0:raise ValueError('Missing counter or preempted original-policy quality run')
    metrics('before')
    with (root/'requests.jsonl').open('w') as requests,(root/'responses.jsonl').open('w') as responses,(root/'outcomes.jsonl').open('w') as outcomes:
        def execute(kind,indices,phase):
            nonlocal calls
            prompts=[bykey[kind,i]['prompt_token_ids'] for i in indices];calls+=1;call=calls
            payload=dict(model=config['model'],prompt=prompts if len(prompts)>1 else prompts[0],
                add_special_tokens=False,temperature=0.,seed=42,max_tokens=CAPS[kind],return_token_ids=True)
            requests.write(json.dumps(dict(call=call,phase=phase,dataset=kind,indices=indices,payload=payload))+'\n');requests.flush()
            before=time.monotonic_ns();reply=post(port,'v1/completions',payload)
            responses.write(json.dumps(dict(call=call,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n');responses.flush();results=[]
            for index,choice in zip(indices,choices(reply,prompts,CAPS[kind]),strict=True):
                item=data[kind][index];old=stock[kind,index];exact=choice['token_ids']==old['token_ids']
                if exact and choice['text']==old['text']:passed=native_scores[kind,index]
                elif kind=='humaneval':
                    code=code_answer(choice['text'],item);identity=(index,code)
                    if identity not in memo:memo[identity]=sandbox(code,item,spec['docker_image'])
                    passed=memo[identity]
                else:
                    answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(item['answer'])
                row=dict(phase=phase,dataset=kind,index=index,source_call=call,choice=choice,
                    native_passed=native_scores[kind,index],passed=bool(passed),original_tokens_identical=exact)
                outcomes.write(json.dumps(row)+'\n');outcomes.flush();results.append(row)
            return results
        # Exact original B6 companions, twice, before the remaining corpus.
        canaries={};canary_passed=True;repeat_mismatches=[]
        for repeat in range(2):
            for kind,indices in CANARIES:
                rows=execute(kind,indices,f'canary{repeat}')
                if any(r['native_passed'] and not r['passed'] for r in rows):canary_passed=False
                if repeat:
                    changed=[dict(dataset=r['dataset'],index=r['index']) for r in rows if
                        r['choice']['token_ids']!=canaries[r['dataset'],r['index']]['choice']['token_ids'] or
                        r['choice']['text']!=canaries[r['dataset'],r['index']]['choice']['text']]
                    repeat_mismatches+=changed
                    if changed:canary_passed=False
                for r in rows:canaries[r['dataset'],r['index']]=r
            if not canary_passed:break
        metrics('after_canary')
        if canary_passed:
            # Reuse predetermined second-repeat responses; do not sample/select a better answer.
            for key,row in canaries.items():
                value=dict(row,phase='full',reused_from='canary1');records[key]=value;outcomes.write(json.dumps(value)+'\n')
            outcomes.flush()
            for kind,items in data.items():
                selected=[r for r in inputs if r['dataset']==kind];size=1 if kind=='retrieval' else 6
                if [r['index'] for r in selected]!=list(range(len(items))):raise ValueError('Original batch order changed')
                for start in range(0,len(selected),size):
                    batch=selected[start:start+size];keys={(kind,r['index']) for r in batch}
                    if keys<=records.keys():continue
                    if keys&records.keys():raise ValueError('Canary reuse changed an original batch')
                    if clock()-began>3000:raise TimeoutError('Bounded original-policy quality run; partial evidence retained')
                    for r in execute(kind,[r['index'] for r in batch],'full'):records[r['dataset'],r['index']]=r
                    (root/'partial.json').write_text(json.dumps(complete_result(expected,records),indent=2)+'\n')
                    if any(r['native_passed'] and not r['passed'] for r in records.values()):break
                if any(r['native_passed'] and not r['passed'] for r in records.values()):break
        metrics('after')
    result=complete_result(expected,records);result.update(completed=True,canary_passed=canary_passed,
        measured_minutes=(clock()-began)/60,HTTP_calls=calls,reused_canary_full_rows=12 if canary_passed else 0,
        canary_repeat_mismatches=repeat_mismatches,canary_native_correct_candidate_incorrect=[dict(dataset=k,index=i) for (k,i),r in canaries.items() if r['native_passed'] and not r['passed']],
        scope='Original nativePP6/engine42/canonicalGPUorder/.8/BF16/APCoff quality only. OriginalB6math-code/B1retrieval prompts/natural512/1024/128limits preserved; no answers/tests enter HTTP. Original fullstock outputs/grades reused. Two exact-companion canary repeats must pass/no-loss and match before the remaining full1501; predetermined canary1 rows reused once. Stop on first functional regression. No Mirage, general quality guarantee, speed or final600s qualification.')
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    context=contract(spec);path=Path(spec['serving_canary'])
    if sha(path)!=spec['serving_canary_sha256'] or not json.loads(path.read_text())['canary_passed']:
        raise ValueError('Require original PP6 API known-case control first')
    reference_screen.screen=lambda *a,**kw:screen(*a,**kw,context=context)
    reference_screen.run(args,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
