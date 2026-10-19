"""Independent native tool-loop diagnostic with explicit120s work/energy bounds."""
import json
import math
from pathlib import Path
import runpy

from prepare_partition import ROOT, HERE, PERF, sha, save
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from inference_31b_native_bounds import bounds
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_flops import coefficients
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards, hardware, metric

PEAK = 1124100000000000


def audit():
    source = Path(__file__).resolve(); archive = HERE/'audit_sources'/(sha(source)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if archive.exists(): assert archive.read_bytes() == source.read_bytes()
    else: archive.write_bytes(source.read_bytes())
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native-parallel120-20261018-v1'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False, pending=True))); return
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    path = HERE/'native_parallel_spec_v1.json'; assert sha(path) == manifest['source_sha256'][str(path)]
    spec = json.loads(path.read_text()); location = job/'worker/campaign_location.json'
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report = dict(closed=True, receipt=receipt, short_native_diagnostic_complete=False,
        valid_600second_window=False, full_quality_qualified=False, native_task_quality_qualified=False,
        sustained_50pct_qualified=False, promoted=False, auditor_source_archive=str(archive),
        scope='Native concurrent real-tool diagnostic only. Original sampling/long caps and dynamic histories retained. '
              'Full-wall completed-work rates are distinct from server phase latencies; unfinished replies are bounded. '
              'No600s/alltenminute, original1501 no-loss or paired native task-quality qualification.')
    read = lambda p: list(map(json.loads, p.read_text().splitlines())) if p.exists() else []
    try:
        assert run is not None, 'Model campaign did not start'
        summary = json.loads((run/'summary.json').read_text()); config = json.loads((run/'config.json').read_text())
        window = json.loads((run/'performance/window.json').read_text())
        begin, end = window['start_monotonic'], window['end_monotonic']; seconds = end-begin
        assert 0 < seconds <= 120 and summary['budget_minutes'] == 2
        assert begin == summary['measured_start_monotonic'] and end == summary['measured_end_monotonic']
        assert (config['context_length'], config['compaction_tokens'], config['max_output_tokens'], config['thinking_budget']) == (32768,24576,16384,4096)
        assert all(config[k] is None for k in ('temperature','top_p','seed'))
        assigned = summary['assigned_tasks']; tasks = json.loads((Path(spec['prepared'])/'selected-tasks.json').read_text())['selected']
        assert [(r['task_number'],r['instance_id']) for r in assigned] == [(r['number'],r['instance_id']) for r in tasks[:len(assigned)]]
        assert len({r['instance_id'] for r in assigned}) == len(assigned) and summary['actor_lanes'] == 6
        progress = read(run/'progress.jsonl'); assert len(progress) == summary['attempted']
        starts = {}; finishes = {}; errors = []; files = []
        for p in sorted((run/'episodes').glob('*/provider_calls.jsonl')):
            files.append(p)
            for row in read(p):
                key = p.parent.name+':'+str(row['call_id'])
                if row['type'] == 'start':
                    assert key not in starts; starts[key] = row
                elif row['type'] == 'finish':
                    assert key not in finishes; finishes[key] = row
                else: errors.append(dict(task=p.parent.name, **row))
        assert finishes.keys() <= starts.keys()
        ledger = coefficients(json.loads((Path(config['model_dir'])/'config.json').read_text()))
        assert ledger['projections_per_query'] == 58573455360 and ledger['head_per_sample'] == 2818572288
        work = bounds(starts, finishes, ledger, begin, end)
        minutes = [bounds(starts, finishes, ledger, begin+i*60, min(begin+(i+1)*60,end)) for i in range(math.ceil(seconds/60))]
        report.update(run=str(run), seconds=seconds, summary=summary, useful_work=work,
            useful_BF16_reference_MFU_pct_lower=100*work['useful_FLOPs_lower']/(seconds*PEAK),
            useful_BF16_reference_MFU_pct_upper=100*work['useful_FLOPs_upper']/(seconds*PEAK),
            completed_uncached_prefill_tokens_per_full_wall_second=work['completed_uncached_prompt_tokens']/seconds,
            completed_output_tokens_per_full_wall_second=work['completed_generated_tokens']/seconds,
            one_minute_work_bounds=minutes, provider_errors=errors,
            natural_completed_reply_at_least512_tokens_observed=any(n>=512 for n in work['completed_generated_lengths']),
            natural_completed_reply_at_least1024_tokens_observed=any(n>=1024 for n in work['completed_generated_lengths']))
        observed = [r for r in read(run/'performance/server_metrics.jsonl') if 'metrics' in r]
        first = [r for r in observed if r['after']['monotonic_ns']/1e9 <= begin]
        last = [r for r in observed if r['after']['monotonic_ns']/1e9 <= end]
        assert first and last
        a,b = first[-1]['metrics'],last[-1]['metrics']
        delta = lambda name:metric(b,name)-metric(a,name)
        report['server_latency_observations'] = dict(
            first_snapshot_before_ns=first[-1]['before']['monotonic_ns'], last_snapshot_after_ns=last[-1]['after']['monotonic_ns'],
            prefill_seconds_sum=delta('request_prefill_time_seconds_sum'), decode_seconds_sum=delta('request_decode_time_seconds_sum'),
            prefill_count=delta('request_prefill_time_seconds_count'),decode_count=delta('request_decode_time_seconds_count'),
            scope='Server histogram deltas between observed snapshots, which need not contain the same completed calls '
                  'as client120s bounds. No unsupported per-query phase throughput inferred from a count-only join.')
        for sample in observed:
            assert parse_metrics(sample['raw']) == sample['metrics']
            preempt = [v for k,v in sample['metrics'].items() if k.startswith('vllm:num_preemptions_total{')]
            assert preempt and all(v==0 for v in preempt)
        folder = run/'native_parallel'
        for edge in ('before','after'):
            rows = json.loads((folder/(edge+'.json')).read_text())['results']
            verify_policy(rows); verify_placement(rows,spec['pp_layer_partition'])
        actual = json.loads((folder/'actual_workers.json').read_text())
        assert len(actual)==6 and {(r['rank'],r['uuid']) for r in actual}==set(enumerate(spec['serving_gpu_uuids']))
        steps = [r for r in read(run/'request_pipeline_steps.jsonl') if r['phase']=='native_ADK6' and r['total_tokens'] and begin <= r['monotonic_ns']/1e9 <= end]
        assert steps and all(r['isolated'] and r['token_budget']==1024 and 0<r['total_tokens']<=1024 and
            len(r['scheduled'])==1 and r['pipeline_batches']==7 for r in steps)
        report['maximum_running_requests'] = max(r['running'] for r in steps)
        report['hardware'] = hardware(run/'performance',begin,end,spec['serving_gpu_uuids'])
        report['power_energy'] = boards(run/'performance/boards.csv',begin,end,spec['serving_gpu_uuids'])
        report['device_provenance'] = device_provenance(job,run,spec,begin,end,report['hardware'])
        report['collector_closure'] = collector_closure(run/'performance')
        whole = json.loads((job/'whole_job_window.json').read_text()); assert whole['start_monotonic']<begin<end<whole['end_monotonic']
        report['whole_cold_model_seconds'] = whole['end_monotonic']-whole['start_monotonic']
        report['whole_cold_model_power_energy'] = boards(job/'whole_job_boards.csv',whole['start_monotonic'],whole['end_monotonic'],spec['serving_gpu_uuids'])
        errors_before_cutoff = [r for r in errors if r.get('error') not in ('CancelledError','KeyboardInterrupt') or r['finished_ns']/1e9 < end-.1]
        report['short_native_diagnostic_complete'] = bool(receipt['exit_code']==0 and not receipt['timed_out'] and seconds==120 and
            work['completed_calls']>0 and not errors_before_cutoff and summary['errors']==0 and
            report['hardware']['all_six_DRAM_PCIe_coverage_passed'] and report['power_energy']['min_power_coverage']>=.995 and
            report['whole_cold_model_power_energy']['min_power_coverage']>=.995)
        report['source_sha256'] = {str(p):sha(p) for p in files+[run/'performance/server_metrics.jsonl',run/'performance/window.json',
            run/'performance/boards.csv',run/'summary.json',run/'config.json',run/'progress.jsonl',run/'request_pipeline_steps.jsonl']}
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
    report.setdefault('source_sha256',{}).update({str(p):sha(p) for p in (source, path, job/'job.json', job/'receipt.json',
        PERF/'inference_31b_native_bounds.py',PERF/'test_inference_31b_native_bounds.py')})
    if receipt['exit_code']!=0: report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-24:])
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'native_parallel120_v1/queue')
    if run is not None: retain(run,HERE.parent/'native_parallel120_v1/run')
    save(HERE/'native_parallel_closed_audit_v1.json',report)
    print(json.dumps({k:report.get(k) for k in ('closed','short_native_diagnostic_complete','useful_BF16_reference_MFU_pct_lower',
        'useful_BF16_reference_MFU_pct_upper','maximum_running_requests','audit_failure')}))


if __name__=='__main__': audit()
