"""Same-engine2K/1K/2K native prefill screen on the heterogeneous PP partition."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_partition_screen as partition
from inference_adk_flops import coefficients,request_flops
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS,boards,hardware
from inference_adk_request_screen import matched,post,sha

PHASES=(('budget2048_before',2048),('budget1024',1024),('budget2048_after',2048))


def contract(spec):
    cache=partition.contract(spec);path=Path(spec['budget_scheduler_module'])
    if path.parent!=Path(spec['scheduler_module']).parent or sha(path)!=spec['budget_scheduler_module_sha256']:
        raise ValueError('Effective-budget scheduler changed or is outside the mounted bundle')
    proof_path=Path(spec['partition_short_screen'])
    if sha(proof_path)!=spec['partition_short_screen_sha256']:raise ValueError('Closed partition evidence changed')
    proof=json.loads(proof_path.read_text())
    if not proof['short_screen_passed'] or proof['conservative_useful_throughput_ratio_to_retained_native']<=1:
        raise ValueError('Require the independently improved native partition first')
    return cache


def configure(benchmark,spec,cache):
    partition.configure(benchmark,spec,cache);normalize=benchmark.normalize
    def budgeted(config,prepared=None):
        value=normalize(config,prepared);i=value['vllm_extra_args'].index('--scheduler-cls')
        value['vllm_extra_args'][i+1]='inference_31b_prefill_budget.BudgetScheduler';return value
    benchmark.normalize=budgeted


def screen(selected,config,directory,worker,*,clock,spec):
    original=partition.original;inputs,reference=original.context(spec);expected=original.answers(spec);began=clock()
    folder=directory/'budget_screen';folder.mkdir();phases={}
    (folder/'actual_workers.json').write_text(json.dumps(original.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def placement(name):
        value=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n');partition.verify_placement(value['results'],spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    placement('placement_before')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for phase,budget in PHASES:
            temporary=directory/'request_pipeline_mode.tmp';temporary.write_text(json.dumps(dict(phase=phase,isolated=False,token_budget=budget)))
            temporary.replace(directory/'request_pipeline_mode.json');metrics(phase+'_before_warmup')
            def execute(index,warmup=False):
                payload=dict(model=config['model'],prompt=inputs[index]['prompt_token_ids'],add_special_tokens=False,
                    temperature=0.,seed=42,max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                requests.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                row=dict(phase=phase,warmup=warmup,index=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                responses.write(json.dumps(row)+'\n');responses.flush();grade=original.validated(reply,payload['prompt'],reference[index],expected[index])
                grades.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,**grade))+'\n');grades.flush()
                if not grade['public_grader_passed']:raise ValueError('Original correct near32K public answer lost')
                return row
            execute(original.INDICES[0],True);metrics(phase+'_before');start=clock();rows=list(map(execute,original.INDICES));end=clock()
            metrics(phase+'_after');phases[phase]=dict(start_monotonic=start,end_monotonic=end,wall_seconds=end-start,responses=rows)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
            if phase!=PHASES[0][0] and (not matched(phases[PHASES[0][0]]['responses'],rows) or any(
                    a['reply']['choices'][0][key]!=b['reply']['choices'][0][key]
                    for a,b in zip(phases[PHASES[0][0]]['responses'],rows,strict=True) for key in ('text','finish_reason'))):
                raise ValueError('Same-engine2K/1K frozen token/text/finish/top5/logprob gate failed')
    placement('placement_after');steps=[json.loads(l) for l in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    for phase,budget in PHASES:
        useful=[r for r in steps if r['phase']==phase and r['total_tokens']]
        if not useful or any(r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 or r['token_budget']!=budget or r['total_tokens']>budget for r in useful) or not any(r['total_tokens']==budget for r in useful):
            raise ValueError('Missing actual native effective-budget/7slot/singleton witness')
    result=dict(completed=True,promoted=False,budget_exhausted=False,short_quality_screen_passed=True,
        measured_responses=18,warmup_responses=3,phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},
        conservative_gain=min(phases[n]['wall_seconds'] for n in ('budget2048_before','budget2048_after'))/phases['budget1024']['wall_seconds'],
        generated_token_counts={k:[len(r['reply']['choices'][0]['token_ids']) for r in v['responses']] for k,v in phases.items()},
        measured_minutes=(clock()-began)/60,full_candidate_quality_qualified=False,sustained_50pct_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        scope='Same heterogeneous native PP engine; original2K capacity, effective native2048/1024/2048 scheduling cap only. '
            'Original six31489-token prompts/natural128cap/greedy42/QAT/BF16/cache0/preempt0. Original public correctness and '
            'exact same-engine token/text/finish/top5/logprob5e-4 gates apply across all three phases. Actual1024-token batches required. '
            'No full1501/1458-correct no-loss, nativeSWE/long-generation or600s milestone qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def server_phase_rates(folder,name,generated):
    before=json.loads((folder/(name+'_before.metrics.json')).read_text())['metrics']
    after=json.loads((folder/(name+'_after.metrics.json')).read_text())['metrics']
    def delta(metric):
        prefix='vllm:'+metric+'{';keys=[k for k in after if k.startswith(prefix)]
        if not keys or any(k not in before for k in keys):raise ValueError('Missing native server phase metric')
        return sum(after[k]-before[k] for k in keys)
    if delta('request_prefill_time_seconds_count')!=6 or delta('request_decode_time_seconds_count')!=6:
        raise ValueError('Server phase brackets must exclude warmup and contain six requests')
    prefill=delta('request_prefill_time_seconds_sum');decode=delta('request_decode_time_seconds_sum')
    if prefill<=0 or decode<=0:raise ValueError('Require positive native prefill/decode phase times')
    return dict(uncached_prefill_tokens_per_server_prefill_second=188934/prefill,
        decode_queries_excluding_first_per_server_decode_second=(sum(generated)-6)/decode,
        summed_server_prefill_seconds=prefill,summed_server_decode_seconds=decode,measured_requests=6,
        scope='Six measured serial requests only, warmup excluded by metric brackets. Server phase rates differ from complete wall throughput.')


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    partition.original.pipeline.native.run(args,spec,configure=setup)
    readout(args,spec)


def readout(args,spec):
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory']);inputs,_=partition.original.context(spec)
    ledger=coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()));report={}
    for name,_ in PHASES:
        phase=json.loads((directory/'budget_screen'/(name+'.json')).read_text());start,end=phase['start_monotonic'],phase['end_monotonic']
        generated=[len(r['reply']['choices'][0]['token_ids']) for r in phase['responses']]
        work=sum(request_flops(ledger,len(inputs[r['index']]['prompt_token_ids']),0,n)['total'] for r,n in zip(phase['responses'],generated,strict=True))
        report[name]=dict(wall_seconds=end-start,useful_FLOPs=work,useful_BF16_reference_MFU_pct=100*work/((end-start)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
            uncached_prefill_tokens_per_full_wall_second=188934/(end-start),output_tokens_per_full_wall_second=sum(generated)/(end-start),
            decode_queries_excluding_first_per_full_wall_second=(sum(generated)-6)/(end-start),
            server_phase_rates=server_phase_rates(directory/'budget_screen',name,generated),
            hardware=hardware(directory/'performance',start,end,spec['serving_gpu_uuids']),power_energy=boards(directory/'performance/boards.csv',start,end,spec['serving_gpu_uuids']))
    (args.output/'diagnostic_measurement.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
