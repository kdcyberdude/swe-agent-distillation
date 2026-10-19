"""Independently regrade the bounded natural1K math/code canary."""
import json
from pathlib import Path
import runpy
import sys

from audit_partition import ROOT,HERE,collector_closure,peak,sha
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware
from inference_quality import code_answer,datasets,numeric_answer,sandbox

CASES=[('gsm8k',i) for i in (85,408,340,*range(828,834))]+[('humaneval',i) for i in range(126,132)]
CAPS=dict(gsm8k=512,humaneval=1024)


def evaluate(run,spec):
    folder=run/'budget_canary';summary=json.loads((folder/'result.json').read_text());data=datasets(spec)
    ref=spec['b1_reference']
    for path,digest in ref['sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original B1 reference changed')
    stock={(r['dataset'],r['index']):r for r in map(json.loads,Path(ref['outputs']).read_text().splitlines())}
    scores={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,Path(ref['grades']).read_text().splitlines())}
    inputs={(r['dataset'],r['index']):r['prompt_token_ids'] for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines())}
    requests=[json.loads(l) for l in (folder/'requests.jsonl').read_text().splitlines()];responses=[json.loads(l) for l in (folder/'responses.jsonl').read_text().splitlines()]
    n=len(requests);expected=[(repeat,k,i) for repeat in range(2) for k,i in CASES]
    if not 1<=n<=30 or len(responses)!=n or [r['call'] for r in requests]!=list(range(1,n+1)) or {r['call'] for r in responses}!=set(range(1,n+1)):
        raise ValueError('Missing/duplicate natural canary calls')
    replies={r['call']:r for r in responses};losses=[];unstable=[];previous={};grades=[]
    for call,(repeat,kind,index) in zip(requests,expected,strict=False):
        if (call['repeat'],call['dataset'],call['index'])!=(repeat,kind,index):raise ValueError('Changed canary prefix/order')
        key=kind,index;row=replies[call['call']];reply=row['reply'];choice=reply['choices'][0];usage=reply['usage'];prompt=inputs[key]
        payload=dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=CAPS[kind],return_token_ids=True)
        if call['payload']!=payload or scores[key] is not True or len(reply['choices'])!=1 or choice['index']!=0 or not 1<=len(choice['token_ids'])<=CAPS[kind] or choice['finish_reason'] not in ('stop','length'):
            raise ValueError('Original correct-case prompt/cap/policy changed')
        if usage['prompt_tokens']!=len(prompt) or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Changed work/cache accounting')
        exact=all(choice[k]==stock[key][k] for k in ('token_ids','text'))
        if exact:passed=scores[key]
        elif kind=='humaneval':passed=sandbox(code_answer(choice['text'],data[kind][index]),data[kind][index],spec['docker_image'])
        else:
            answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
        if not passed:losses.append(dict(dataset=kind,index=index))
        if repeat and any(choice[k]!=previous[key][k] for k in ('token_ids','text','finish_reason')):unstable.append(dict(dataset=kind,index=index))
        previous[key]=choice;grades.append(dict(call=call['call'],repeat=repeat,dataset=kind,index=index,passed=bool(passed),exact_B1_tokens_and_text=exact))
        if (losses or unstable) and call['call']!=n:raise ValueError('Canary continued after first failure')
    if n<30 and not(losses or unstable):raise ValueError('Incomplete canary without declared stopping failure')
    if peak(responses)!=1:raise ValueError('Preserve serial one-request quality policy')
    for path in (folder/'before.metrics.json',folder/'after.metrics.json'):
        value=json.loads(path.read_text());parsed=parse_metrics(value['raw']);counters=[v for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{')]
        if parsed!=value['metrics'] or not counters or any(v!=0 for v in counters):raise ValueError('Missing/nonzero original preemption evidence')
    counts=spec['pp_layer_partition']
    for name in ('placement_before','placement_after'):
        rows=json.loads((folder/(name+'.json')).read_text())['results']
        if len(rows)!=6 or {r['worker_rank'] for r in rows}!=set(range(6)):raise ValueError('Missing actual native partition')
        for i,row in enumerate(sorted(rows,key=lambda r:r['worker_rank'])):
            start,end=sum(counts[:i]),sum(counts[:i+1])
            if (row['start_layer'],row['end_layer'])!=(start,end) or row['actual_layer_indices']!=list(range(start,end)) or row['full_attention_indices']!=[j for j in range(start,end) if (j+1)%6==0]:raise ValueError('Loaded layers changed')
    steps=[r for r in map(json.loads,(run/'request_pipeline_steps.jsonl').read_text().splitlines()) if r['phase']=='quality_canary' and r['total_tokens']]
    if not steps or any(r['isolated'] or r['token_budget']!=1024 or not 0<r['total_tokens']<=1024 or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in steps):raise ValueError('Missing actual1K-cap/singleton/7slot execution')
    full=any(r['total_tokens']==1024 for r in steps);maximum=max(r['total_tokens'] for r in steps)
    if ('actual_full_1K_batches_observed' in summary and summary['actual_full_1K_batches_observed']!=full) or ('maximum_actual_scheduled_tokens' in summary and summary['maximum_actual_scheduled_tokens']!=maximum):raise ValueError('Incorrect actual batch-size diagnostics')
    begin,end=summary['quality_start_monotonic'],summary['quality_end_monotonic']
    if any(not(begin<=r['before_ns']/1e9<r['after_ns']/1e9<=end) for r in responses):raise ValueError('Quality work is outside its interval')
    passed=n==30 and not losses and not unstable
    if summary['short_canary_passed']!=passed or summary['native_correct_candidate_incorrect']!=losses or summary['repeat_mismatches']!=unstable:raise ValueError('Controller and independent grades differ')
    return dict(short_canary_passed=passed,original_natural_responses=n,independent_grades=grades,native_correct_candidate_incorrect=losses,repeat_mismatches=unstable,
        full_quality_qualified=False,sustained_50pct_qualified=False,quality_start_monotonic=begin,quality_end_monotonic=end,actual_full_1K_batches_observed=full,maximum_actual_scheduled_tokens=maximum)


def audit():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native1k-natural-canary-20261018-v1';receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for source,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest)!=digest:raise ValueError('Missing archived source')
    path=HERE/'budget_canary_spec_v1.json'
    if sha(path)!=manifest['source_sha256'][str(path)]:raise ValueError('Admitted canary spec changed')
    spec=json.loads(path.read_text());run=None
    if (job/'worker/campaign_location.json').exists():run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    report=dict(closed=True,receipt=receipt,short_canary_passed=False,full_quality_qualified=False,sustained_50pct_qualified=False)
    if receipt.get('exit_code')==0:
        report.update(evaluate(run,spec));report['collector_closure']=collector_closure(run/'performance')
        begin,end=report['quality_start_monotonic'],report['quality_end_monotonic'];report['power_energy']=boards(run/'performance/boards.csv',begin,end,spec['serving_gpu_uuids']);report['hardware']=hardware(run/'performance',begin,end,spec['serving_gpu_uuids'])
        report['observation_coverage_passed']=report['power_energy']['min_power_coverage']>=.995 and report['hardware']['all_six_DRAM_PCIe_coverage_passed']
    else:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-12:]) if (job/'log.txt').exists() else None
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain'];destination=HERE.parent/'budget_natural_canary_v1';retain(job,destination/'queue')
    if run is not None:retain(run,destination/'run')
    report.update(scope='Quality-only original15-correct-case canary twice. Independent public regrading and repeat/work checks. Prior final-control energy failure remains failed; no full1501/no-loss or600s qualification.',source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),path)})
    output=HERE/'budget_canary_closed_audit_v1.json';output.write_text(json.dumps(report,indent=2)+'\n');print(output);return report


if __name__=='__main__':audit()
