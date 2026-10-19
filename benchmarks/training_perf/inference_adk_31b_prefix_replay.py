"""Replay the original seven-call quality prefix under1K/2K/1K native caps."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_partition_quality_diagnostic as diagnostic
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import post
from inference_quality import datasets,numeric_answer

INDICES=(85,408,340,828,829,830,831)
BUDGETS=(1024,2048,1024)


def screen(selected,config,directory,worker,*,clock,spec):
    began=clock();folder=directory/'prefix_replay';folder.mkdir();key=lambda r:(r['dataset'],r['index'])
    def records(path):return {key(r):r for r in map(json.loads,Path(path).read_text().splitlines())}
    inputs=records(spec['reference_requests']);stock=records(spec['b1_reference']['outputs']);scores=records(spec['b1_reference']['grades']);data=datasets(spec)['gsm8k']
    if any(scores['gsm8k',i]['passed'] is not True or not 0<len(inputs['gsm8k',i]['prompt_token_ids'])<1024 for i in INDICES):raise ValueError('Require the exact original correct short prefix')
    (folder/'actual_workers.json').write_text(json.dumps(diagnostic.canary.target.partition.original.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def placement(name):
        value=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n');diagnostic.canary.target.partition.verify_placement(value['results'],spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    placement('placement_before');metrics('before');grades=[];choices={};call=0
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for repeat,budget in enumerate(BUDGETS):
            phase='prefix_'+str(repeat);temporary=directory/'request_pipeline_mode.tmp'
            temporary.write_text(json.dumps(dict(phase=phase,isolated=False,token_budget=budget)));temporary.replace(directory/'request_pipeline_mode.json')
            for index in INDICES:
                call+=1;prompt=inputs['gsm8k',index]['prompt_token_ids']
                payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
                requests.write(json.dumps(dict(call=call,repeat=repeat,phase=phase,dataset='gsm8k',index=index,token_budget=budget,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                responses.write(json.dumps(dict(call=call,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n');responses.flush()
                choice=diagnostic.canary.target.partition.original.pipeline.original.choices(reply,[prompt],512)[0];choices[repeat,index]=choice
                answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[index]['answer'])
                grades.append(dict(call=call,repeat=repeat,dataset='gsm8k',index=index,token_budget=budget,original_correct=True,public_grader_passed=passed,
                    original_B1_tokens_and_text_identical=all(choice[k]==stock['gsm8k',index][k] for k in ('token_ids','text'))))
                (folder/'grades.json').write_text(json.dumps(grades,indent=2)+'\n')
    metrics('after');placement('placement_after')
    steps=[r for r in map(json.loads,(directory/'request_pipeline_steps.jsonl').read_text().splitlines()) if r['phase'].startswith('prefix_') and r['total_tokens']]
    for repeat,budget in enumerate(BUDGETS):
        actual=[r for r in steps if r['phase']=='prefix_'+str(repeat)]
        if not actual or any(r['isolated'] or r['token_budget']!=budget or r['total_tokens']>=1024 or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in actual):raise ValueError('Budget bound or changed native singleton/seven-slot execution')
    comparisons={str(repeat):{str(i):all(choices[repeat,i][k]==choices[0,i][k] for k in ('token_ids','text','finish_reason')) for i in INDICES} for repeat in (1,2)}
    end=clock();tail=wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    result=dict(completed=True,budget_exhausted=False,promoted=False,diagnostic_complete=True,measured_minutes=(end-began)/60,
        quality_start_monotonic=began,quality_end_monotonic=end,board_tail=tail,pp_layer_partition=spec['pp_layer_partition'],grades=grades,
        all21_public_correct=all(g['public_grader_passed'] for g in grades),same_engine_prefix_comparisons=comparisons,
        all_prefixes_token_text_finish_identical=all(all(v.values()) for v in comparisons.values()),budget_never_binds=True,maximum_actual_scheduled_tokens=max(r['total_tokens'] for r in steps),
        full_quality_qualified=False,sustained_50pct_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        scope='Original seven-call GSM85/408/340/828-831 prefix, serial natural512/greedy42,1K/2K/1K. Record all21 causal observations even if wrong; no candidate quality gate is relaxed. No warmup before first original prefix. Original loss remains binding; no MFU/fullquality/sustained promotion.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    cache=diagnostic.contract(spec)
    def setup(benchmark):
        diagnostic.canary.target.configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    diagnostic.canary.target.partition.original.pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
