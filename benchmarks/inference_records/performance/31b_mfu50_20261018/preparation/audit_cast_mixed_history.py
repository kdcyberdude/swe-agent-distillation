"""Independent closure and first-divergence diagnostics for native mixed batches."""
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT,HERE,sha,save
from audit_long_context_v2 import frozen,peak
from audit_natural_pipeline import useful_work
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware

PHASES=('serial_before','mixed6','serial_after')


def difference(before,after):
    a,b=(r['reply']['choices'][0] for r in (before,after))
    x,y=a['token_ids'],b['token_ids'];first=next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),None)
    if first is None and len(x)!=len(y):first=min(len(x),len(y))
    logs=[];changed=0
    for u,v in zip(a['logprobs']['top_logprobs'],b['logprobs']['top_logprobs']):
        changed+=u.keys()!=v.keys();logs.extend(abs(u[k]-v[k]) for k in u.keys()&v.keys())
    return dict(tokens_identical=x==y,text_identical=a['text']==b['text'],finish_identical=a['finish_reason']==b['finish_reason'],
        first_different_generated_token=first,top5_ID_set_mismatches=changed,
        max_logprob_absolute_difference=max(logs) if logs else None,frozen_5e_4_passed=frozen(before,after))


def audit(*,label='adk-31b-cast-mixed-history-20261018-v1',stem='cast_mixed_history',extra_validator=None):
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py');archive.parent.mkdir(exist_ok=True)
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/(stem+'_spec_v1.json');assert sha(path)==manifest['source_sha256'][str(path)]
    spec=json.loads(path.read_text());location=job/'worker/campaign_location.json'
    run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report=dict(closed=True,receipt=receipt,frozen_mixed_history_qualified=False,promoted=False,
        full_quality_qualified=False,sustained_50pct_qualified=False,ADK_actor_executed=False,
        scope='Short native serial/mixed6/serial diagnostic. Keep original token/text/finish/top5/logprob5e-4 gates; '
              'report first divergence without changing thresholds. Raw phase measurements are not qualified gains '
              'after a frozen gate failure. Native agent/SWE including long replies and full quality remain the final scope.')
    read=lambda p:list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
    try:
        assert run is not None,'No campaign location';folder=run/'natural_pipeline'
        requests=read(folder/'requests.jsonl');responses=read(folder/'responses.jsonl')
        calls={(r['phase'],r['session']):r for r in requests};replies={(r['phase'],r['session']):r for r in responses}
        assert len(calls)==len(requests) and len(replies)==len(responses) and replies.keys()<=calls.keys()
        report['observed_responses']=len(responses)
        data=json.loads(Path(spec['data']).read_text());assert sha(Path(spec['data']))==spec['data_sha256']
        prompts=[s['turns'][0]['prompt_token_ids'] for s in data['sessions']];checks={};measurements={};diffs={}
        for key,row in replies.items():
            assert key[0] in PHASES and key[1] in range(6);prompt=prompts[key[1]];choice=row['reply']['choices'][0];usage=row['reply']['usage']
            assert calls[key]['payload']==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                max_tokens=2048,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
            assert len(row['reply']['choices'])==1 and choice['index']==0 and 0<len(choice['token_ids'])<=2048 and choice['finish_reason'] in ('stop','length')
            assert usage['prompt_tokens']==len(prompt) and usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0 and frozen(row,row)
        for phase in PHASES:
            phasepath=folder/(phase+'.json')
            if not phasepath.exists():continue
            value=json.loads(phasepath.read_text());rows=[replies[phase,i] for i in range(6)];assert value['responses']==rows
            a,b=value['start_monotonic'],value['end_monotonic'];assert a<b and all(a<=r['before_ns']/1e9<r['after_ns']/1e9<=b for r in rows)
            checks[phase+'_HTTP_peak']=peak(rows)==(6 if phase=='mixed6' else 1)
            diffs[phase]=[dict(session=i,**difference(replies['serial_before',i],row)) for i,row in enumerate(rows)]
            checks[phase+'_frozen']=all(r['frozen_5e_4_passed'] for r in diffs[phase])
            steps=[r for r in read(run/'request_pipeline_steps.jsonl') if r['phase']==phase and r['total_tokens']]
            checks[phase+'_scheduler']=bool(steps) and all(not r['isolated'] and r['token_budget']==1024 and 0<r['total_tokens']<=1024 and
                r['total_tokens']==sum(r['scheduled'].values()) and r['pipeline_batches']==7 for r in steps)
            checks[phase+'_actual_batch']=bool(steps) and (max(len(r['scheduled']) for r in steps)>=2 if phase=='mixed6' else all(len(r['scheduled'])==1 for r in steps))
            for edge in ('before','after'):
                record=json.loads((folder/(phase+'_'+edge+'.metrics.json')).read_text());assert parse_metrics(record['raw'])==record['metrics']
                preempt=[v for k,v in record['metrics'].items() if k.startswith('vllm:num_preemptions_total{')];assert preempt and all(v==0 for v in preempt)
            generated=[len(r['reply']['choices'][0]['token_ids']) for r in rows]
            work=sum(useful_work(len(p),n) for p,n in zip(prompts,generated,strict=True))
            power=boards(run/'performance/boards.csv',a,b,spec['serving_gpu_uuids']);counters=hardware(run/'performance',a,b,spec['serving_gpu_uuids'])
            measurements[phase]=dict(wall_seconds=b-a,useful_FLOPs=work,useful_BF16_reference_MFU_pct=100*work/((b-a)*1124100000000000),
                generated_counts=generated,completed_output_tokens_per_wall_second=sum(generated)/(b-a),
                uncached_prefill_tokens_per_wall_second=sum(map(len,prompts))/(b-a),hardware=counters,power_energy=power)
            checks[phase+'_coverage']=power['min_power_coverage']>=.995 and counters['all_six_DRAM_PCIe_coverage_passed']
        report.update(independent_checks=checks,first_divergence_diagnostics=diffs,measurements=measurements)
        if extra_validator is not None:
            report['selective_prefill_admission']=extra_validator(run,spec)
            checks['selective_prefill_admission']=report['selective_prefill_admission']['qualified']
        expected={(phase,i) for phase in PHASES for i in range(6)}
        assert calls.keys()==replies.keys()==expected,'Incomplete phases, including any stop after a frozen failure'
        for edge in ('before','after'):
            rows=json.loads((folder/(edge+'.json')).read_text())['results'];verify_policy(rows);verify_placement(rows,spec['pp_layer_partition'])
        actual=json.loads((folder/'actual_workers.json').read_text());assert len(actual)==6 and {(r['rank'],r['uuid']) for r in actual}==set(enumerate(spec['serving_gpu_uuids']))
        report['collector_closure']=collector_closure(run/'performance')
        first=json.loads((folder/'serial_before.json').read_text());last=json.loads((folder/'serial_after.json').read_text())
        report['device_provenance']=device_provenance(job,run,spec,first['start_monotonic'],last['end_monotonic'],measurements['mixed6']['hardware'])
        whole=json.loads((job/'whole_job_window.json').read_text())
        report['whole_cold_model_power_energy']=boards(job/'whole_job_boards.csv',whole['start_monotonic'],whole['end_monotonic'],spec['serving_gpu_uuids'])
        report['whole_cold_model_seconds']=whole['end_monotonic']-whole['start_monotonic']
        report['frozen_mixed_history_qualified']=bool(receipt['exit_code']==0 and not receipt['timed_out'] and all(checks.values()) and report['whole_cold_model_power_energy']['min_power_coverage']>=.995)
        if report['frozen_mixed_history_qualified']:
            report['conservative_gain']=min(measurements[k]['wall_seconds'] for k in ('serial_before','serial_after'))/measurements['mixed6']['wall_seconds']
    except Exception as error:report['audit_failure']=type(error).__name__+': '+str(error)
    report['source_sha256']={str(p):sha(p) for p in (source,path,job/'job.json',job/'receipt.json')}
    if run is not None:
        report['run']=str(run)
        for p in list((run/'natural_pipeline').glob('*.json*'))+[run/'request_pipeline_steps.jsonl']:
            if p.is_file():report['source_sha256'][str(p)]=sha(p)
    if receipt['exit_code']!=0:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-24:])
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/(stem+'_v1')/'queue')
    if run is not None:retain(run,HERE.parent/(stem+'_v1')/'run')
    save(HERE/(stem+'_closed_audit_v1.json'),report)
    print(json.dumps({k:report.get(k) for k in ('closed','observed_responses','frozen_mixed_history_qualified','conservative_gain','audit_failure')}))


if __name__=='__main__':audit()
