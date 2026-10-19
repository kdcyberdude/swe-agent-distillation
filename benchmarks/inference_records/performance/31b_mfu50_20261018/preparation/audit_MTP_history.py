"""Independently grade first natural MTP responses and matching resource windows."""
from datetime import datetime
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT,HERE,sha,save
from audit_cast_quality import device_provenance
from audit_long_context_v2 import frozen,peak
from audit_natural_pipeline import useful_work
from audit_partition import collector_closure
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_mtp_local_bootstrap import validate_runtime
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware

PHASES=('native_before','MTP','native_after');SESSIONS=(0,4)
SCHEDULER='inference_31b_mtp_history_budget.HistoryBudgetScheduler'


def evaluate(job,spec):
    read=lambda p:list(map(json.loads,p.read_text().splitlines()))
    assert sha(Path(spec['data']))==spec['data_sha256'];data=json.loads(Path(spec['data']).read_text())
    prompts={i:data['sessions'][i]['turns'][0]['prompt_token_ids'] for i in SESSIONS}
    assert [len(prompts[i]) for i in SESSIONS]==[4101,25585] and data['maximum_output_tokens']==2048
    all_rows={};phases={};runs={};intervals={}
    for phase in PHASES:
        location=json.loads((job/'worker'/phase/'campaign_location.json').read_text());run=Path(location['directory']);runs[phase]=run
        if 'history_ports' in spec:assert json.loads((run/'server_config.json').read_text())['port']==spec['history_ports'][phase]
        folder=run/'mtp_history';requests=read(folder/'requests.jsonl');responses=read(folder/'responses.jsonl')
        assert 1<=len(responses)==len(requests)<=2
        failed=[]
        for i,(request,row) in enumerate(zip(requests,responses,strict=True)):
            session=SESSIONS[i];prompt=prompts[session]
            assert request==dict(session=session,payload=dict(model=spec['overrides']['model'],prompt=prompt,
                add_special_tokens=False,temperature=0.,seed=42,max_tokens=2048,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5))
            assert row['session']==session and row['before_ns']<row['after_ns'] and frozen(row,row)
            reply=row['reply'];assert len(reply['choices'])==1;choice=reply['choices'][0];usage=reply['usage']
            assert choice['index']==0 and 0<len(choice['token_ids'])<=2048 and choice['finish_reason'] in ('stop','length')
            assert usage['prompt_tokens']==len(prompt) and usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0
            if phase!='native_before' and not frozen(all_rows['native_before',session],row):
                failed.append(session);assert i+1==len(responses),'Another candidate request followed the first difference'
            all_rows[phase,session]=row
        summary=json.loads((run/'summary.json').read_text());assert summary['completed_responses']==len(responses)
        assert summary['phase']==phase and summary['frozen_mismatch_sessions']==failed
        assert summary['phase_numerical_gate_passed']==(len(responses)==2 and not failed)
        a,b=summary['start_monotonic'],summary['end_monotonic'];intervals[phase]=(a,b)
        assert a<b and peak(responses)==1 and all(a<=r['before_ns']/1e9<r['after_ns']/1e9<=b for r in responses)
        steps=[r for r in read(run/'mtp_history_steps.jsonl') if r['phase']==phase and r['total_tokens']]
        assert steps and all(r['token_budget']==1024 and r['engine_capacity']==2048 and 0<r['total_tokens']<=1024 and
            len(r['scheduled'])==1 and sum(r['scheduled'].values())==r['total_tokens'] and r['pipeline_batches']==7 and
            r['speculative']==(phase=='MTP') for r in steps)
        measurements={}
        for edge in ('before','after'):
            placement=json.loads((folder/(edge+'_placement.json')).read_text())['results']
            verify_policy(placement);verify_placement(placement,spec['pp_layer_partition'])
            runtime=json.loads((folder/(edge+'_runtime.json')).read_text())['results']
            if phase=='MTP':validate_runtime(runtime,after=edge=='after')
            else:
                assert len(runtime)==6 and {r['rank'] for r in runtime}==set(range(6))
                assert all(not r['speculative_config_present'] and r['speculator'] is None and
                    r['runner_module']=='vllm.v1.worker.gpu.model_runner' and r['scheduler_class']==SCHEDULER and
                    r['engine_token_capacity']==2048 and r['pipeline_batches']==7 for r in runtime)
            raw=json.loads((folder/(edge+'.metrics.json')).read_text());values=parse_metrics(raw['raw']);assert values==raw['metrics']
            preempt=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')];assert preempt and all(v==0 for v in preempt)
            measurements[edge]=values
        owners=json.loads((folder/'actual_workers.json').read_text());assert len(owners)==6
        assert {(r['rank'],r['uuid']) for r in owners}==set(enumerate(spec['serving_gpu_uuids']))
        def delta(metric):
            keys=[k for k in measurements['after'] if k.startswith('vllm:'+metric+'{')]
            assert keys and all(k in measurements['before'] for k in keys)
            return sum(measurements['after'][k]-measurements['before'][k] for k in keys)
        assert all(delta(m+'_count')==len(responses) for m in ('request_prefill_time_seconds','request_decode_time_seconds'))
        prefill=delta('request_prefill_time_seconds_sum');decode=delta('request_decode_time_seconds_sum');assert prefill>0 and decode>0
        power=boards(run/'performance/boards.csv',a,b,spec['serving_gpu_uuids']);counters=hardware(run/'performance',a,b,spec['serving_gpu_uuids'])
        assert power['min_power_coverage']>=.995 and counters['all_six_DRAM_PCIe_coverage_passed']
        generated=[len(r['reply']['choices'][0]['token_ids']) for r in responses]
        prompt_tokens=sum(len(prompts[r['session']]) for r in responses)
        work=sum(useful_work(len(prompts[r['session']]),n) for r,n in zip(responses,generated,strict=True))
        phases[phase]=dict(completed_responses=len(responses),frozen_mismatch_sessions=failed,
            generated_token_counts=generated,wall_seconds=b-a,useful_FLOPs=work,
            useful_MFU_pct_diagnostic_only=100*work/((b-a)*1124100000000000),
            uncached_prefill_tokens_per_full_wall_second=prompt_tokens/(b-a),output_tokens_per_full_wall_second=sum(generated)/(b-a),
            prefill_tokens_per_summed_server_prefill_second=prompt_tokens/prefill,
            generation_queries_excluding_first_per_summed_server_decode_second=(sum(generated)-len(responses))/decode,
            summed_server_prefill_seconds=prefill,summed_server_decode_seconds=decode,
            power_energy=power,hardware=counters,collector_closure=collector_closure(run/'performance'),
            device_provenance=device_provenance(job,run,spec,a,b,counters))
    assert all(intervals[a][1]<intervals[b][0] for a,b in zip(PHASES,PHASES[1:]))
    passed=all(p['completed_responses']==2 and not p['frozen_mismatch_sessions'] for p in phases.values()) and max(phases['MTP']['generated_token_counts'])>=512
    observed=json.loads((job/'worker/result.json').read_text());assert observed['frozen_long_history_MTP_gate_passed']==passed
    whole=json.loads((job/'worker/whole_job_window.json').read_text());assert whole['start_monotonic']<intervals['native_before'][0]<intervals['native_after'][1]<whole['end_monotonic']
    cold=boards(job/'worker/whole_job_boards.csv',whole['start_monotonic'],whole['end_monotonic'],spec['serving_gpu_uuids']);assert cold['min_power_coverage']>=.995
    return dict(frozen_long_history_MTP_gate_passed=passed,phase_measurements=phases,
        short_response_window_gain=min(phases[p]['wall_seconds'] for p in ('native_before','native_after'))/phases['MTP']['wall_seconds'] if passed else None,
        whole_three_cold_engines_seconds=whole['end_monotonic']-whole['start_monotonic'],whole_three_cold_engines_power_energy=cold,
        separate_per_engine_cold_energy_qualified=False)


def audit(version=3):
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    job=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-MTP-natural-history-20261018-v{version}'
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/f'MTP_history_spec_v{version}.json';assert manifest['source_sha256'][str(path)]==sha(path);spec=json.loads(path.read_text())
    report=dict(closed=True,receipt=receipt,frozen_long_history_MTP_gate_passed=False,
        full_quality_qualified=False,native_task_quality_qualified=False,sustained_50pct_qualified=False,promoted=False,
        auditor_sha256=sha(source),spec_sha256=sha(path),
        scope='Two first-turn retained SWE histories, three fresh engines, natural2048/greedy42/frozen5e-4. No native actors/task-quality/fullcorpus/600s claim.')
    try:
        report.update(evaluate(job,spec));report['frozen_long_history_MTP_gate_passed'] &= receipt['exit_code']==0 and not receipt['timed_out']
    except Exception as error:report['audit_failure']=type(error).__name__+': '+str(error)
    started=datetime.fromisoformat(json.loads((job/'launch.json').read_text())['started_utc'])
    attempts=sorted(p for p in (Path(spec['prepared'])/'runs').glob('*') if p.is_dir()
        and datetime.strptime(p.name.split('-')[0],'%Y%m%dT%H%M%SZ').replace(tzinfo=started.tzinfo)>=started)
    report['attempt_directories']=list(map(str,attempts))
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/f'MTP_history_v{version}/queue')
    for run in attempts:retain(run,HERE.parent/f'MTP_history_v{version}/runs'/run.name)
    save(HERE/f'MTP_history_closed_audit_v{version}.json',report)
    print(json.dumps({k:report.get(k) for k in ('closed','frozen_long_history_MTP_gate_passed','short_response_window_gain','audit_failure')}))


if __name__=='__main__':audit()
