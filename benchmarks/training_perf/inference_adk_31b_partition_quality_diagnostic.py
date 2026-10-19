"""Four natural case831 responses to separate PP placement from the1K cap."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_budget_canary as canary
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import post,sha
from inference_quality import datasets,numeric_answer

BUDGETS=(2048,1024,2048,1024)


def contract(spec):
    cache=canary.target.partition.original.pipeline.contract(spec)
    if spec['pp_layer_partition'] not in ([10]*6,[12,12,8,9,7,12]):raise ValueError('Only original and failed candidate placements')
    for key in ('partition_witness_module','budget_scheduler_module'):
        path=Path(spec[key])
        if path.parent!=Path(spec['scheduler_module']).parent or sha(path)!=spec[key+'_sha256']:raise ValueError('Changed mounted observer/scheduler')
    for path,digest in spec['b1_reference']['sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original qualified B1 reference changed')
    path=Path(spec['quality_failure'])
    if sha(path)!=spec['quality_failure_sha256']:raise ValueError('Original failed quality gate changed')
    failure=json.loads(path.read_text())
    if failure['short_canary_passed'] or failure['first_original_correct_loss']!=dict(dataset='gsm8k',index=831):raise ValueError('Require the retained first public failure')
    return cache


def screen(selected,config,directory,worker,*,clock,spec):
    began=clock();folder=directory/'partition_quality_diagnostic';folder.mkdir()
    data=datasets(spec)['gsm8k'][831];ref=spec['b1_reference'];key='gsm8k',831
    def records(path):return {(v['dataset'],v['index']):v for v in map(json.loads,Path(path).read_text().splitlines())}
    prompt=records(spec['reference_requests'])[key]['prompt_token_ids'];stock=records(ref['outputs'])[key]
    if records(ref['grades'])[key]['passed'] is not True or not 0<len(prompt)<1024:raise ValueError('Require original correct short case831')
    (folder/'actual_workers.json').write_text(json.dumps(canary.target.partition.original.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def placement(name):
        value=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n');canary.target.partition.verify_placement(value['results'],spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    placement('placement_before');metrics('before');choices=[];grades=[]
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for call,budget in enumerate(BUDGETS,1):
            phase='case831_'+str(call);mode=dict(phase=phase,isolated=False,token_budget=budget)
            temporary=directory/'request_pipeline_mode.tmp';temporary.write_text(json.dumps(mode));temporary.replace(directory/'request_pipeline_mode.json')
            payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
            requests.write(json.dumps(dict(call=call,phase=phase,dataset=key[0],index=key[1],token_budget=budget,payload=payload))+'\n');requests.flush()
            before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
            responses.write(json.dumps(dict(call=call,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n');responses.flush()
            choice=canary.target.partition.original.pipeline.original.choices(reply,[prompt],512)[0];choices.append(choice)
            answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data['answer'])
            grades.append(dict(call=call,token_budget=budget,original_correct=True,public_grader_passed=passed,
                original_B1_tokens_and_text_identical=all(choice[k]==stock[k] for k in ('token_ids','text'))))
            (folder/'grades.json').write_text(json.dumps(grades,indent=2)+'\n')
    metrics('after');placement('placement_after')
    steps=[r for r in map(json.loads,(directory/'request_pipeline_steps.jsonl').read_text().splitlines()) if r['phase'].startswith('case831_') and r['total_tokens']]
    for call,budget in enumerate(BUDGETS,1):
        rows=[r for r in steps if r['phase']=='case831_'+str(call)]
        if not rows or any(r['isolated'] or r['token_budget']!=budget or r['total_tokens']>=1024 or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in rows):raise ValueError('Require native unbound-budget singleton/seven-slot witnesses')
    end=clock();tail=wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    exact=all(all(c[k]==choices[0][k] for k in ('token_ids','text','finish_reason')) for c in choices[1:])
    result=dict(completed=True,budget_exhausted=False,promoted=False,diagnostic_complete=True,measured_minutes=(end-began)/60,
        quality_start_monotonic=began,quality_end_monotonic=end,board_tail=tail,pp_layer_partition=spec['pp_layer_partition'],grades=grades,
        all_four_public_correct=all(g['public_grader_passed'] for g in grades),all_four_token_text_finish_identical=exact,
        maximum_scheduled_tokens=max(r['total_tokens'] for r in steps),budget_never_binds=True,
        full_quality_qualified=False,sustained_50pct_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        scope='Matched original case831 only, native2K/1K/2K/1K, natural512/greedy42. No answers enter HTTP. Record allfour causal observations even if wrong; this is not a candidate quality gate. Original canary failure stays binding. No MFU, full-quality or sustained claim.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        canary.target.configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    canary.target.partition.original.pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
