"""Independent closure of the original near32K natural-stopping screen."""
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_metrics import parse_metrics
from inference_quality import numeric_answer


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def frozen(a,b):
    left,right=[r['reply']['choices'][0] for r in (a,b)]
    if any(left[k]!=right[k] for k in ('token_ids','text','finish_reason')):return False
    p,q=left['logprobs']['top_logprobs'],right['logprobs']['top_logprobs']
    return len(p)==len(q)==len(left['token_ids']) and all(
        len(u)==len(v)==5 and u.keys()==v.keys() and all(math.isfinite(u[k]) and math.isfinite(v[k]) and abs(u[k]-v[k])<=.0005 for k in u)
        for u,v in zip(p,q,strict=True))


def peak(rows):
    events=sorted([(r['before_ns'],1) for r in rows]+[(r['after_ns'],-1) for r in rows])
    active=high=0
    for _,change in events:active+=change;high=max(active,high)
    if active!=0 or any(r['before_ns']>=r['after_ns'] for r in rows):raise ValueError('Invalid HTTP intervals')
    return high


def audit(*,recover_reporting=False):
    label='adk-31b-original-near32k-isolated-screen-20261018-v2'
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label;receipt=json.loads((job/'receipt.json').read_text())
    manifest=json.loads((job/'job.json').read_text());spec_path=HERE/'long_context_spec_v2.json';spec=json.loads(spec_path.read_text())
    report=dict(closed=True,receipt=receipt,short_screen_passed=False,full_candidate_quality_qualified=False,sustained_50pct_qualified=False)
    for source,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest)!=digest:raise ValueError('Archived source missing or changed')
    run=None
    if (job/'worker/campaign_location.json').exists():run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    if recover_reporting:
        retained=json.loads((run/'summary.json').read_text()) if run is not None else {}
        if receipt['exit_code']!=1 or not (job/'log.txt').read_text().rstrip().endswith("KeyError: 'budget_exhausted'") or not retained.get('completed') or 'budget_exhausted' in retained:
            raise ValueError('Not the declared post-work summary-schema failure')
        report.update(runtime_completed=False,recovered_after_reporting_failure=True,original_queue_exit_code=1)
    if receipt['exit_code']==0 or recover_reporting:
        if run is None:raise ValueError('Missing actual campaign location')
        folder=run/'long_context_screen';requests=[json.loads(l) for l in (folder/'requests.jsonl').read_text().splitlines()]
        responses=[json.loads(l) for l in (folder/'responses.jsonl').read_text().splitlines()]
        identity=lambda r:(r['phase'],r['warmup'],r['index'])
        expected={(phase,False,i) for phase in ('native_before','isolated6','native_after') for i in range(12,18)}
        expected|={(phase,True,12) for phase in ('native_before','isolated6','native_after')}
        if len(requests)!=21 or len(responses)!=21 or {identity(r) for r in requests}!=expected or {identity(r) for r in responses}!=expected:
            raise ValueError('Missing/duplicate original21-response work')
        calls={identity(r):r for r in requests};replies={identity(r):r for r in responses}
        inputs={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines())}
        reference={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['b1_reference']['outputs']).read_text().splitlines())}
        record=next(r for r in spec['datasets'] if r['name']=='retrieval');labels=Path(record['path'])
        if sha(labels)!=record['sha256']:raise ValueError('Original public labels changed')
        answers=[numeric_answer(r['answer']) for r in map(json.loads,labels.read_text().splitlines())]
        if len(answers)!=18:raise ValueError('Original public corpus incomplete')
        for key,call in calls.items():
            payload=call['payload'];response=replies[key];choice=response['reply']['choices'][0];usage=response['reply']['usage']
            original=reference['retrieval',key[2]]
            if (payload!=dict(model=spec['overrides']['model'],prompt=inputs['retrieval',key[2]]['prompt_token_ids'],add_special_tokens=False,
                    temperature=0.,seed=42,max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                    or len(response['reply']['choices'])!=1 or choice['index']!=0
                    or len(payload['prompt'])!=31489 or not 1<=len(choice['token_ids'])<=128 or usage['prompt_tokens']!=31489
                    or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0
                    or choice['finish_reason']!='stop' or numeric_answer(choice['text']) is None or numeric_answer(choice['text'])!=answers[key[2]] or not frozen(response,response)):
                raise ValueError('Original near32K work/output/natural-stop gate failed')
            native=replies['native_before',False,key[2]]
            if not key[1] and not frozen(native,response):raise ValueError('Independent frozen output/top5/logprob gate failed')
        for path in folder.glob('*.metrics.json'):
            raw=json.loads(path.read_text())['raw'];values=parse_metrics(raw)
            counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
            if not counters or any(v!=0 for v in counters):raise ValueError('Missing/nonzero raw preemption counter')
        if len(list(folder.glob('*.metrics.json')))!=6:raise ValueError('Missing original metric brackets')
        peaks={phase:peak([r for r in responses if r['phase']==phase]) for phase in ('native_before','isolated6','native_after')}
        if peaks!=dict(native_before=1,isolated6=6,native_after=1):raise ValueError('HTTP concurrency changed')
        steps=[json.loads(l) for l in (run/'request_pipeline_steps.jsonl').read_text().splitlines()]
        useful=[r for r in steps if r['phase']=='isolated6' and r['total_tokens']]
        if not useful or any(not r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in useful):raise ValueError('Lost singleton/7slot witness')
        summary=json.loads((run/'summary.json').read_text())
        if recover_reporting:measurements=json.loads((HERE/'long_context_recovered_measurements_v2.json').read_text())['measurements']
        else:measurements=json.loads((job/'worker/diagnostic_measurement.json').read_text())
        def work(generated):
            n=31489+generated-1
            local=1024*1025//2+(n-1024)*1024
            return n*58573455360+50*32768*local+10*65536*n*(n+1)//2+generated*2818572288
        for name,row in measurements.items():
            actual_work=sum(work(len(replies[name,False,i]['reply']['choices'][0]['token_ids'])) for i in range(12,18))
            if row['useful_FLOPs']!=actual_work:raise ValueError('Changed useful-work numerator')
            expected_MFU=100*actual_work/(row['wall_seconds']*1124.1e12)
            if not math.isclose(row['useful_BF16_reference_MFU_pct'],expected_MFU,rel_tol=1e-12):raise ValueError('Changed MFU denominator')
            path=folder/(name+'.json');phase=json.loads(path.read_text())
            if row['wall_seconds']!=phase['end_monotonic']-phase['start_monotonic']:raise ValueError('Mismatched measurement interval')
            expected_rows=[replies[name,False,i] for i in range(12,18)]
            if phase['responses']!=expected_rows or any(not (phase['start_monotonic']<=r['before_ns']/1e9<r['after_ns']/1e9<=phase['end_monotonic']) for r in expected_rows):
                raise ValueError('Measured work is not bracketed by the reported phase interval')
        coverage=all(r['hardware']['all_six_DRAM_PCIe_coverage_passed'] and r['power_energy']['min_power_coverage']>=.995 for r in measurements.values())
        report.update(short_screen_passed=coverage,short_quality_screen_passed=True,hardware_energy_coverage_passed=coverage,HTTP_peak=peaks,original_natural_replies_verified=21,
            candidate_nonempty_singleton_batches=len(useful),summary=summary,measurements=measurements,
            source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve()),str(spec_path):sha(spec_path),str(folder/'requests.jsonl'):sha(folder/'requests.jsonl'),str(folder/'responses.jsonl'):sha(folder/'responses.jsonl')})
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    destination=HERE.parent/('long_context_screen_v2_recovered' if recover_reporting else 'long_context_screen_v2');retain(job,destination/'queue')
    if run is not None:retain(run,destination/'run')
    path=HERE/('long_context_workload_recovery_v2.json' if recover_reporting else 'long_context_closed_audit_v2.json');path.write_text(json.dumps(report,indent=2)+'\n');print(path)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--recover-reporting',action='store_true')
    audit(recover_reporting=parser.parse_args().recover_reporting)
