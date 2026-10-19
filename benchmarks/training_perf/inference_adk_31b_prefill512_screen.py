"""Same original-placement engine: native2K/512/2K useful near32K work."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_prefill_budget_screen as prior
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import matched,post,sha

PHASES=(('native2048_before',2048),('native512',512),('native2048_after',2048))


def contract(spec):
    cache=prior.partition.original.pipeline.contract(spec);prior.partition.original.context(spec);prior.partition.original.answers(spec)
    if spec['pp_layer_partition']!=[10]*6:raise ValueError('Keep the original layer/GPU architecture assignment')
    for key in ('partition_witness_module','prefill512_scheduler_module'):
        path=Path(spec[key])
        if path.parent!=Path(spec['scheduler_module']).parent or sha(path)!=spec[key+'_sha256']:raise ValueError('Changed mounted native observer/scheduler')
    path=Path(spec['placement_diagnostic'])
    if sha(path)!=spec['placement_diagnostic_sha256']:raise ValueError('Closed placement diagnostic changed')
    proof=json.loads(path.read_text())
    if not proof['diagnostics']['original']['diagnostic_complete'] or not proof['diagnostics']['original']['all_four_public_correct'] or not proof['diagnostics']['original']['all_four_token_text_finish_identical']:
        raise ValueError('Require the fresh original-placement case831 control first')
    return cache


def configure(benchmark,spec,cache):
    prior.partition.configure(benchmark,spec,cache);normalize=benchmark.normalize
    def budgeted(config,prepared=None):
        value=normalize(config,prepared);index=value['vllm_extra_args'].index('--scheduler-cls')
        value['vllm_extra_args'][index+1]='inference_31b_prefill512.Prefill512Scheduler';return value
    benchmark.normalize=budgeted


def screen(selected,config,directory,worker,*,clock,spec):
    original=prior.partition.original;inputs,reference=original.context(spec);expected=original.answers(spec);began=clock()
    folder=directory/'prefill512_screen';folder.mkdir();phases={}
    (folder/'actual_workers.json').write_text(json.dumps(original.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def placement(name):
        value=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n');prior.partition.verify_placement(value['results'],spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    placement('placement_before');failure=None
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for phase,budget in PHASES:
            temporary=directory/'request_pipeline_mode.tmp';temporary.write_text(json.dumps(dict(phase=phase,isolated=False,token_budget=budget)));temporary.replace(directory/'request_pipeline_mode.json')
            def execute(index,warmup=False):
                payload=dict(model=config['model'],prompt=inputs[index]['prompt_token_ids'],add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                requests.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                row=dict(phase=phase,warmup=warmup,index=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                responses.write(json.dumps(row)+'\n');responses.flush();grade=original.validated(reply,payload['prompt'],reference[index],expected[index])
                grades.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,**grade))+'\n');grades.flush()
                return row,grade['public_grader_passed']
            metrics(phase+'_before_warmup');warm,passed=execute(original.INDICES[0],True)
            if not passed:failure=dict(phase=phase,index=original.INDICES[0],reason='public_warmup_loss');break
            metrics(phase+'_before');start=clock();rows=[]
            for index in original.INDICES:
                row,passed=execute(index);rows.append(row)
                if not passed:failure=dict(phase=phase,index=index,reason='public_measured_loss');break
            end=clock();metrics(phase+'_after');phases[phase]=dict(start_monotonic=start,end_monotonic=end,wall_seconds=end-start,responses=rows)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
            if failure:break
            if phase!=PHASES[0][0] and (not matched(phases[PHASES[0][0]]['responses'],rows) or any(a['reply']['choices'][0][k]!=b['reply']['choices'][0][k] for a,b in zip(phases[PHASES[0][0]]['responses'],rows,strict=True) for k in ('text','finish_reason'))):
                failure=dict(phase=phase,reason='same_engine_frozen_token_text_finish_top5_or_logprob_gate');break
    placement('placement_after');steps=[r for r in map(json.loads,(directory/'request_pipeline_steps.jsonl').read_text().splitlines()) if r['total_tokens']]
    for phase,budget in PHASES:
        if phase not in phases:continue
        actual=[r for r in steps if r['phase']==phase]
        if not actual or any(r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 or r['token_budget']!=budget or r['total_tokens']>budget for r in actual) or not any(r['total_tokens']==budget for r in actual):raise ValueError('Missing actual native budget/singleton/seven-slot execution')
    end=clock();tail=wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    passed=len(phases)==3 and failure is None
    result=dict(completed=True,budget_exhausted=False,promoted=False,short_quality_screen_passed=passed,failure=failure,pp_layer_partition=spec['pp_layer_partition'],
        phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},measured_minutes=(end-began)/60,board_tail=tail,
        conservative_gain=min(phases[k]['wall_seconds'] for k in ('native2048_before','native2048_after'))/phases['native512']['wall_seconds'] if passed else None,
        full_candidate_quality_qualified=False,sustained_50pct_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        scope='New original-placement native2K/512/2K candidate; all60 layers retain original GPU architecture,2K capacity and original QAT/BF16/KV/32K/greedy42. Original six31489-token retrieval prompts and natural128cap. Stop after first public or same-engine frozen token/text/finish/top5/5e-4 loss. No relaxation of prior heterogeneous quality failure, full1501/1458no-loss or600s milestone claim.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    prior.partition.original.pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
