"""Original near32K functional quality plus exact same-engine paired-output screen."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import inference_adk_31b_request_pipeline_screen as pipeline
from inference_adk_flops import coefficients,request_flops
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS,boards,hardware
from inference_adk_request_screen import matched,post,sha
from inference_quality import numeric_answer

PHASES=(('native_before',False),('isolated6',True),('native_after',False))
INDICES=tuple(range(12,18))


def context(spec):
    for path,digest in spec['long_context_sources_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original near32K source changed')
    inputs={r['index']:r for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines()) if r['dataset']=='retrieval'}
    reference={r['index']:r for r in map(json.loads,Path(spec['b1_reference']['outputs']).read_text().splitlines()) if r['dataset']=='retrieval'}
    grades={r['index']:r['passed'] for r in map(json.loads,Path(spec['b1_reference']['grades']).read_text().splitlines()) if r['dataset']=='retrieval'}
    if any(len(inputs[i]['prompt_token_ids'])!=31489 or len(reference[i]['token_ids'])!=11
           or reference[i]['finish_reason']!='stop' or grades[i] is not True for i in INDICES):
        raise ValueError('Preserve all six original correct31489-token natural-stop cases')
    return inputs,reference


def answers(spec):
    record=next(r for r in spec['datasets'] if r['name']=='retrieval');path=Path(record['path'])
    if sha(path)!=record['sha256']:raise ValueError('Original public retrieval labels changed')
    data=[json.loads(line) for line in path.read_text().splitlines()]
    if len(data)!=18:raise ValueError('Original retrieval corpus incomplete')
    values={i:numeric_answer(data[i]['answer']) for i in INDICES}
    if any(v is None for v in values.values()):raise ValueError('Missing original numeric answer')
    return values


def validated(reply,prompt,reference,expected):
    choice=pipeline.original.choices(reply,[prompt],128)[0]
    if choice['finish_reason']!='stop':raise ValueError('Original near32K natural stop required')
    if not matched([dict(reply=reply)],[dict(reply=reply)]) or any(len(v)!=5 for v in choice['logprobs']['top_logprobs']):
        raise ValueError('Near32K top5/finite/uncached work gate failed')
    answer=numeric_answer(choice['text'])
    return dict(public_grader_passed=answer is not None and answer==expected,
        original_B1_tokens_identical=choice['token_ids']==reference['token_ids'],
        original_B1_text_identical=choice['text']==reference['text'])


def screen(selected,config,directory,worker,*,clock,spec):
    inputs,reference=context(spec);expected=answers(spec);began=clock();folder=directory/'long_context_screen';folder.mkdir()
    lock=threading.Lock();phases={}
    (folder/'actual_workers.json').write_text(json.dumps(pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for phase,isolated in PHASES:
            temporary=directory/'request_pipeline_mode.tmp';temporary.write_text(json.dumps(dict(phase=phase,isolated=isolated)))
            temporary.replace(directory/'request_pipeline_mode.json');metrics(phase+'_before')
            def execute(index,warmup=False):
                prompt=inputs[index]['prompt_token_ids']
                payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                with lock:requests.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                row=dict(phase=phase,warmup=warmup,index=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                with lock:responses.write(json.dumps(row)+'\n');responses.flush()
                grade=validated(reply,prompt,reference[index],expected[index])
                with lock:grades.write(json.dumps(dict(phase=phase,warmup=warmup,index=index,**grade))+'\n');grades.flush()
                if not grade['public_grader_passed']:raise ValueError('Original correct near32K case lost under public grader')
                return row
            execute(INDICES[0],True)
            start=clock()
            if isolated:
                with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(execute,INDICES))
            else:rows=list(map(execute,INDICES))
            end=clock();metrics(phase+'_after')
            phases[phase]=dict(start_monotonic=start,end_monotonic=end,wall_seconds=end-start,responses=rows)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
            if phase!='native_before' and (not matched(phases['native_before']['responses'],rows) or any(
                    a['reply']['choices'][0][key]!=b['reply']['choices'][0][key] for a,b in zip(phases['native_before']['responses'],rows,strict=True) for key in ('text','finish_reason'))):
                raise ValueError('Near32K same-engine frozen token/top5/logprob gate failed')
    steps=[json.loads(line) for line in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    useful=[r for r in steps if r['phase']=='isolated6' and r['total_tokens']]
    if not useful or any(not r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in useful):
        raise ValueError('Require witnessed request-isolated nonempty native PP6 batches')
    result=dict(completed=True,promoted=False,budget_exhausted=False,short_screen_passed=True,measured_responses=18,warmup_responses=3,
        phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},
        conservative_gain=min(phases[k]['wall_seconds'] for k in ('native_before','native_after'))/phases['isolated6']['wall_seconds'],
        useful_prompt_tokens_each=31489,actual_prompt_occupancy_fraction=31489/32768,
        generated_token_counts={name:[len(r['reply']['choices'][0]['token_ids']) for r in phase['responses']] for name,phase in phases.items()},raw_preemptions=0,cached_tokens=0,
        candidate_nonempty_singleton_batches=len(useful),full_candidate_quality_qualified=False,
        sustained_50pct_qualified=False,ADK_actor_executed=False,valid_10minute_workload=False,
        measured_minutes=(clock()-began)/60,
        scope='Original retrieval12-17,31489useful prompt tokens and original natural128cap/greedy42; '
            'nativeBefore/isolated6/nativeAfter in one originalQAT/BF16/TP1PP6/32K engine,2048chunks/APCoff. '
            'Every response passes original public retrieval grader; same-engine exacttoken/text/finish/top5/logprob5e-4 gate. '
            '18measured+3warmups, no padding/forced generation/reference answers inHTTP. '
            'Short retrieval cohort, distinct from nativeSWE, full32768occupancy, full1458correct/no-loss and600s target.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    cache=pipeline.contract(spec);context(spec);answers(spec)
    def setup(benchmark):
        pipeline.configure(benchmark,spec,cache)
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    pipeline.native.run(args,spec,configure=setup)
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    inputs,reference=context(spec)
    ledger=coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()))
    report={}
    for name,_ in PHASES:
        phase=json.loads((directory/'long_context_screen'/(name+'.json')).read_text());start,end=phase['start_monotonic'],phase['end_monotonic']
        work=sum(request_flops(ledger,len(inputs[r['index']]['prompt_token_ids']),0,len(r['reply']['choices'][0]['token_ids']))['total'] for r in phase['responses'])
        output=sum(len(r['reply']['choices'][0]['token_ids']) for r in phase['responses'])
        report[name]=dict(wall_seconds=end-start,useful_FLOPs=work,
            useful_BF16_reference_MFU_pct=100*work/((end-start)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
            uncached_prefill_tokens_per_full_wall_second=6*31489/(end-start),output_tokens_per_full_wall_second=output/(end-start),
            decode_queries_excluding_first_per_full_wall_second=(output-6)/(end-start),
            hardware=hardware(directory/'performance',start,end,spec['serving_gpu_uuids']),
            power_energy=boards(directory/'performance/boards.csv',start,end,spec['serving_gpu_uuids']))
    (args.output/'diagnostic_measurement.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
