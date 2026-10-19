"""Bounded original near32K screen for one heterogeneous native PP partition."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_long_context_screen_v2 as original
from inference_adk_flops import coefficients,request_flops
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS,boards,hardware
from inference_adk_request_screen import matched,post,sha

PHASES=('partition_before','partition_after')


def contract(spec):
    cache=original.pipeline.contract(spec);original.context(spec);original.answers(spec)
    path=Path(spec['partition_plan'])
    if sha(path)!=spec['partition_plan_sha256']:raise ValueError('Prospective partition plan changed')
    plan=json.loads(path.read_text());counts=spec['pp_layer_partition']
    if counts!=plan['candidate_partition'] or len(counts)!=6 or any(type(n)!=int or n<=0 for n in counts) or sum(counts)!=60:
        raise ValueError('Require all60 original layers in six positive contiguous partitions')
    witness=Path(spec['partition_witness_module'])
    if witness.parent!=Path(spec['scheduler_module']).parent or sha(witness)!=spec['partition_witness_module_sha256']:
        raise ValueError('Loaded-layer observer changed or is outside the mounted bundle')
    return cache


def configure(benchmark,spec,cache):
    original.pipeline.configure(benchmark,spec,cache)
    normalize=benchmark.normalize
    def observed(config,prepared=None):
        value=normalize(config,prepared)
        value['vllm_extra_args']+=['--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
        return value
    benchmark.normalize=observed
    docker=benchmark.docker_command
    def partitioned(config,prepared,directory,name):
        command=docker(config,prepared,directory,name);index=command.index('--entrypoint')
        command[index:index]=['-e','VLLM_PP_LAYER_PARTITION='+','.join(map(str,spec['pp_layer_partition'])),'-e','VLLM_SERVER_DEV_MODE=1']
        return command
    benchmark.docker_command=partitioned


def verify_placement(rows,counts):
    if len(rows)!=6 or {r['worker_rank'] for r in rows}!=set(range(6)):
        raise ValueError('Require six distinct loaded native worker ranks')
    start=0
    for row,count in zip(sorted(rows,key=lambda r:r['worker_rank']),counts,strict=True):
        end=start+count
        if (row['start_layer'],row['end_layer'])!=(start,end) or row['actual_layer_indices']!=list(range(start,end)) or row['partition_env']!=','.join(map(str,counts)):
            raise ValueError('Loaded partition differs from the prospective complete60-layer plan')
        if row['full_attention_indices']!=[i for i in range(start,end) if (i+1)%6==0]:
            raise ValueError('Loaded full/sliding layer placement changed')
        start=end
    if start!=60:raise ValueError('Loaded layers do not cover the original60')


def screen(selected,config,directory,worker,*,clock,spec):
    inputs,reference=original.context(spec);expected=original.answers(spec);began=clock()
    folder=directory/'partition_screen';folder.mkdir();phases={}
    (folder/'actual_workers.json').write_text(json.dumps(original.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def placement(name):
        value=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n');verify_placement(value['results'],spec['pp_layer_partition'])
    placement('placement_before')
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for phase in PHASES:
            temporary=directory/'request_pipeline_mode.tmp';temporary.write_text(json.dumps(dict(phase=phase,isolated=False)))
            temporary.replace(directory/'request_pipeline_mode.json');metrics(phase+'_before')
            def execute(index,warmup=False):
                payload=dict(model=config['model'],prompt=inputs[index]['prompt_token_ids'],add_special_tokens=False,
                    temperature=0.,seed=42,max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                requests.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                row=dict(phase=phase,warmup=warmup,index=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                responses.write(json.dumps(row)+'\n');responses.flush()
                grade=original.validated(reply,payload['prompt'],reference[index],expected[index])
                grades.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,**grade))+'\n');grades.flush()
                if not grade['public_grader_passed']:raise ValueError('Original correct near32K case lost under public grader')
                return row
            execute(original.INDICES[0],True);start=clock();rows=list(map(execute,original.INDICES));end=clock()
            metrics(phase+'_after');phases[phase]=dict(start_monotonic=start,end_monotonic=end,wall_seconds=end-start,responses=rows)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
            if phase==PHASES[-1] and (not matched(phases[PHASES[0]]['responses'],rows) or any(
                    a['reply']['choices'][0][key]!=b['reply']['choices'][0][key]
                    for a,b in zip(phases[PHASES[0]]['responses'],rows,strict=True) for key in ('text','finish_reason'))):
                raise ValueError('Partition same-engine repeat token/text/finish/top5/logprob gate failed')
    steps=[json.loads(line) for line in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    useful=[r for r in steps if r['phase'] in PHASES and r['total_tokens']]
    if not useful or any(r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 or r['total_tokens']>2048 for r in useful):
        raise ValueError('Require native singleton/2048chunk/7slot witnesses')
    placement('placement_after')
    result=dict(completed=True,promoted=False,budget_exhausted=False,short_quality_screen_passed=True,
        pp_layer_partition=spec['pp_layer_partition'],measured_responses=12,warmup_responses=2,
        phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},measured_minutes=(clock()-began)/60,
        generated_token_counts={k:[len(r['reply']['choices'][0]['token_ids']) for r in v['responses']] for k,v in phases.items()},
        raw_preemptions=0,cached_tokens=0,full_candidate_quality_qualified=False,sustained_50pct_qualified=False,
        ADK_actor_executed=False,valid_10minute_workload=False,
        scope='One prospective contiguous heterogeneous PP partition; original native kernels/weights/QAT/BF16/TP1PP6/UUIDorder/'
            'context32768/chunk2048/APCoff and original six31489-token retrieval12-17/natural128cap/greedy42. '
            'Every response passes original public grader; two same-engine serial repeats must match token/text/finish/top5/logprobs5e-4. '
            'Cross-engine old-output identity is diagnostic, not functional qualification. Actual generated counts determine useful work. '
            'No full1501/1458no-loss,600s sustained, full32768 occupancy, nativeSWE or long-generation claim.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    original.pipeline.native.run(args,spec,configure=setup)
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory']);inputs,_=original.context(spec)
    ledger=coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()));report={}
    for name in PHASES:
        phase=json.loads((directory/'partition_screen'/(name+'.json')).read_text());start,end=phase['start_monotonic'],phase['end_monotonic']
        generated=[len(r['reply']['choices'][0]['token_ids']) for r in phase['responses']]
        work=sum(request_flops(ledger,len(inputs[r['index']]['prompt_token_ids']),0,n)['total'] for r,n in zip(phase['responses'],generated,strict=True))
        report[name]=dict(wall_seconds=end-start,useful_FLOPs=work,
            useful_BF16_reference_MFU_pct=100*work/((end-start)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
            uncached_prefill_tokens_per_full_wall_second=6*31489/(end-start),output_tokens_per_full_wall_second=sum(generated)/(end-start),
            decode_queries_excluding_first_per_full_wall_second=(sum(generated)-6)/(end-start),
            hardware=hardware(directory/'performance',start,end,spec['serving_gpu_uuids']),
            power_energy=boards(directory/'performance/boards.csv',start,end,spec['serving_gpu_uuids']))
    (args.output/'diagnostic_measurement.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
