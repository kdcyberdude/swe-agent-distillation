"""Close the current singleton-policy profile; never qualify instrumented speed."""
import json
from pathlib import Path
import runpy
import sqlite3

from prepare_partition import ROOT,HERE,sha,save
from audit_long_context_v2 import frozen,peak
from audit_natural_pipeline import useful_work
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from audit_decode_trace import inventory
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware

PHASES=('serial_before','isolated6','serial_after')


def evaluate(run,spec,job):
    read=lambda p:list(map(json.loads,p.read_text().splitlines()))
    data=json.loads(Path(spec['data']).read_text());assert sha(Path(spec['data']))==spec['data_sha256']
    prompts=[s['turns'][0]['prompt_token_ids'] for s in data['sessions']];folder=run/'natural_pipeline'
    requests=read(folder/'requests.jsonl');responses=read(folder/'responses.jsonl')
    calls={(r['phase'],r['session']):r for r in requests};replies={(r['phase'],r['session']):r for r in responses}
    expected={(p,i) for p in PHASES for i in range(6)}
    assert len(calls)==len(requests)==len(replies)==len(responses)==18 and calls.keys()==replies.keys()==expected
    for key,row in replies.items():
        prompt=prompts[key[1]];reply=row['reply'];usage=reply['usage'];assert len(reply['choices'])==1
        assert calls[key]['payload']==dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,
            temperature=0.,seed=42,max_tokens=2048,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        choice=reply['choices'][0];assert choice['index']==0 and 0<len(choice['token_ids'])<=2048 and frozen(row,row)
        assert choice['finish_reason'] in ('stop','length') and usage['prompt_tokens']==len(prompt)
        assert usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0
        assert frozen(replies['serial_before',key[1]],row),'Unchanged native frozen gate failed'
    steps=read(run/'request_pipeline_steps.jsonl');measurements={};intervals={}
    for phase in PHASES:
        rows=[replies[phase,i] for i in range(6)];value=json.loads((folder/(phase+'.json')).read_text());assert value['responses']==rows
        a,b=value['start_monotonic'],value['end_monotonic'];intervals[phase]=(a,b)
        assert a<b and all(a<=r['before_ns']/1e9<r['after_ns']/1e9<=b for r in rows)
        assert peak(rows)==(6 if phase=='isolated6' else 1)
        selected=[r for r in steps if r['phase']==phase and r['total_tokens']];assert selected
        assert all(r['isolated']==(phase=='isolated6') and r['token_budget']==1024 and 0<r['total_tokens']<=1024 and
            len(r['scheduled'])==1 and sum(r['scheduled'].values())==r['total_tokens'] and r['pipeline_batches']==7 for r in selected)
        if phase=='isolated6':assert max(r['running'] for r in selected)>=2
        for edge in ('before','after'):
            record=json.loads((folder/(phase+'_'+edge+'.metrics.json')).read_text());assert parse_metrics(record['raw'])==record['metrics']
            preempt=[v for k,v in record['metrics'].items() if k.startswith('vllm:num_preemptions_total{')];assert preempt and all(v==0 for v in preempt)
        power=boards(run/'performance/boards.csv',a,b,spec['serving_gpu_uuids']);counters=hardware(run/'performance',a,b,spec['serving_gpu_uuids'])
        assert power['min_power_coverage']>=.995 and counters['all_six_DRAM_PCIe_coverage_passed']
        generated=[len(r['reply']['choices'][0]['token_ids']) for r in rows];work=sum(useful_work(len(p),n) for p,n in zip(prompts,generated,strict=True))
        measurements[phase]=dict(wall_seconds=b-a,generated_token_counts=generated,useful_FLOPs=work,
            useful_MFU_pct_diagnostic_only=100*work/((b-a)*1124100000000000),power_energy=power,hardware=counters)
    assert all(intervals[a][1]<=intervals[b][0] for a,b in zip(PHASES,PHASES[1:]))
    for edge in ('before','after'):
        values=json.loads((folder/(edge+'.json')).read_text())['results'];verify_policy(values);verify_placement(values,spec['pp_layer_partition'])
    owners=json.loads((folder/'actual_workers.json').read_text());assert len(owners)==6
    assert {(r['rank'],r['uuid']) for r in owners}==set(enumerate(spec['serving_gpu_uuids']))
    control=json.loads((run/'cuda_trace/control.json').read_text());events=control['events']
    assert control['profiler']==dict(profiler='cuda',delay_iterations=256,max_iterations=32,ignore_frontend=True)
    assert [r['action'] for r in events]==['start_profile','stop_profile']
    assert [r['phase'] for r in events]==['isolated6','serial_after']
    middle=[replies['isolated6',i] for i in range(6)]
    assert min(r['before_ns'] for r in middle)<=events[0]['before_ns']<=events[0]['after_ns']<=min(r['after_ns'] for r in middle)
    assert max(r['after_ns'] for r in middle)<=events[1]['before_ns']<=events[1]['after_ns']
    databases=list((run/'cuda_trace').glob('decode*.sqlite'));reports=list((run/'cuda_trace').glob('decode*.nsys-rep'))
    assert len(databases)==len(reports)==1 and databases[0].stat().st_size and reports[0].stat().st_size
    trace=inventory(databases[0]);assert set(trace['per_device'])==set(map(str,range(6)))
    with sqlite3.connect(databases[0].resolve().as_uri()+'?mode=ro',uri=True) as connection:
        assert connection.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        identity=connection.execute('SELECT id,uuid,name,busLocation FROM TARGET_INFO_GPU').fetchall()
        assert {r[0] for r in identity}==set(range(6))
        assert all(uuid.removeprefix('GPU-')==spec['serving_gpu_uuids'][gpu].removeprefix('GPU-') for gpu,uuid,*_ in identity)
    a,b=intervals['serial_before'][0],intervals['serial_after'][1]
    whole=json.loads((job/'whole_job_window.json').read_text());assert whole['start_monotonic']<a<b<whole['end_monotonic']
    cold=boards(job/'whole_job_boards.csv',whole['start_monotonic'],whole['end_monotonic'],spec['serving_gpu_uuids']);assert cold['min_power_coverage']>=.995
    summary=json.loads((run/'summary.json').read_text());assert summary['frozen_natural_history_screen_passed'] and summary['profiled_timing_is_diagnostic']
    assert summary['generated_token_counts']=={p:v['generated_token_counts'] for p,v in measurements.items()}
    return dict(observed_responses=18,original_frozen_gates_passed=True,actual_singleton_policy_verified=True,
        diagnostic_phase_measurements=measurements,profile_control=control,trace_inventory=trace,trace_GPU_identity=identity,
        trace_files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in (*databases,*reports)],
        collector_closure=collector_closure(run/'performance'),whole_cold_model_power_energy=cold,
        whole_cold_model_seconds=whole['end_monotonic']-whole['start_monotonic'],
        device_provenance=device_provenance(job,run,spec,a,b,measurements['isolated6']['hardware']))


def audit():
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py');archive.parent.mkdir(exist_ok=True)
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-decode-profile-20261018-v1'
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/'cast_decode_profile_spec_v1.json';assert sha(path)==manifest['source_sha256'][str(path)];spec=json.loads(path.read_text())
    location=job/'worker/campaign_location.json';run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
    attempts=sorted(p for p in (Path(spec['prepared'])/'runs').glob('*') if p.is_dir())
    if run is None and len(attempts)==1:run=attempts[0]
    report=dict(closed=True,receipt=receipt,current_policy_trace_qualified=False,decode_only_coverage_qualified=False,
        full_quality_qualified=False,sustained_50pct_qualified=False,speedup_qualified=False,promoted=False,
        campaign_ready_callback_seen=location.exists(),attempt_directories=list(map(str,attempts)),
        scope='Current cast-preserving singleton-policy natural history profile only. Profiler timing is diagnostic. '
              'Independent trace/scheduler clock and operation analysis still required for decode attribution. '
              'No full1501, native actor/task-quality, uninstrumented gain or sustainedMFU claim.')
    try:
        assert run is not None,'No sole startup attempt or ready campaign'
        report.update(evaluate(run,spec,job));report['current_policy_trace_qualified']=receipt['exit_code']==0 and not receipt['timed_out']
    except Exception as error:report['audit_failure']=type(error).__name__+': '+str(error)
    report['source_sha256']={str(p):sha(p) for p in (source,path,job/'job.json',job/'receipt.json')}
    if run is not None:
        report['run']=str(run)
        for p in list((run/'natural_pipeline').glob('*.json*'))+[run/'request_pipeline_steps.jsonl',run/'cuda_trace/control.json']:
            if p.is_file():report['source_sha256'][str(p)]=sha(p)
    if receipt['exit_code']!=0:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-24:])
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'cast_decode_profile_v1/queue')
    if run is not None:retain(run,HERE.parent/'cast_decode_profile_v1/run')
    save(HERE/'cast_decode_profile_closed_audit_v1.json',report)
    print(json.dumps({k:report.get(k) for k in ('closed','current_policy_trace_qualified','audit_failure')}))


if __name__=='__main__':audit()
