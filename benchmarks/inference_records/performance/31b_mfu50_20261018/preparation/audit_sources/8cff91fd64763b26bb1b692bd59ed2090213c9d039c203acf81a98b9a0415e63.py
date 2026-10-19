"""Close the natural real-history screen without promoting replay or failed gates."""
import json
import math
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT, HERE, sha, save
from audit_long_context_v2 import frozen, peak
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards, hardware

PHASES = ('serial_before', 'isolated6', 'serial_after')


def useful_work(prompt, generated):
    n = prompt+generated-1
    local = min(n, 1024)*(min(n, 1024)+1)//2+max(0, n-1024)*1024
    return n*58573455360+50*32768*local+10*65536*n*(n+1)//2+generated*2818572288


def audit():
    source = Path(__file__).resolve(); archive = HERE/'audit_sources'/(sha(source)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if archive.exists():
        assert archive.read_bytes() == source.read_bytes()
    else:
        archive.write_bytes(source.read_bytes())
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-natural-pipeline-20261018-v1'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False, pending=True))); return
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():
        assert sha(job/'sources'/digest) == digest
    specpath = HERE/'natural_pipeline_spec_v1.json'
    assert sha(specpath) == manifest['source_sha256'][str(specpath)]
    spec = json.loads(specpath.read_text())
    assert sha(Path(spec['data'])) == spec['data_sha256']
    data = json.loads(Path(spec['data']).read_text())
    assert sha(Path(spec['overrides']['model_dir'])/'config.json') == data['model_config_sha256']
    prompts = [s['turns'][0]['prompt_token_ids'] for s in data['sessions']]
    assert len(prompts) == 6 and data['maximum_output_tokens'] == 2048
    read = lambda p: list(map(json.loads, p.read_text().splitlines())) if p.exists() else []
    location = job/'worker/campaign_location.json'
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report = dict(closed=True, receipt=receipt, frozen_natural_history_screen_qualified=False, promoted=False,
        full_quality_qualified=False, sustained_50pct_qualified=False, ADK_actor_executed=False,
        native_agent_SWE_final_goal_satisfied=False, auditor_source_archive=str(archive),
        scope='Short immutable actor-history replay with natural2048 cap/greedy42. Closed-loop native agent/SWE '
              'including long replies remains the final workload. Full-phase metrics include compilation and waits; '
              'no600s/allminute, actor task-success or full-corpus claim.')
    try:
        assert run is not None, 'No model campaign location; retain startup failure'
        folder = run/'natural_pipeline'; requests = read(folder/'requests.jsonl'); responses = read(folder/'responses.jsonl')
        report['observed_requests'], report['observed_responses'] = len(requests), len(responses)
        calls = {(r['phase'], r['session']):r for r in requests}
        replies = {(r['phase'], r['session']):r for r in responses}
        assert len(calls) == len(requests) and len(replies) == len(responses), 'Duplicate first response'
        for key, row in replies.items():
            assert key in calls and key[0] in PHASES and key[1] in range(6)
            call = calls[key]; prompt = prompts[key[1]]; reply = row['reply']; usage = reply['usage']
            assert call['payload'] == dict(model=spec['overrides']['model'], prompt=prompt, add_special_tokens=False,
                temperature=0., seed=42, max_tokens=2048, return_token_ids=True, return_tokens_as_token_ids=True, logprobs=5)
            assert len(reply['choices']) == 1 and reply['choices'][0]['index'] == 0
            choice = reply['choices'][0]
            assert 0 < len(choice['token_ids']) <= 2048 and choice['finish_reason'] in ('stop', 'length') and frozen(row, row)
            assert usage['prompt_tokens'] == len(prompt) and usage['completion_tokens'] == len(choice['token_ids'])
            assert usage['prompt_tokens_details']['cached_tokens'] == 0 and row['before_ns'] < row['after_ns']
        checks = {}; measurements = {}; counts = {}; intervals = {}
        for name in PHASES:
            path = folder/(name+'.json')
            if not path.exists():
                continue
            phase = json.loads(path.read_text()); rows = [replies[name, i] for i in range(6)]
            assert phase['responses'] == rows
            start, end = phase['start_monotonic'], phase['end_monotonic']; assert start < end
            assert math.isclose(end-start, phase['wall_seconds'], rel_tol=1e-12)
            assert all(start <= r['before_ns']/1e9 < r['after_ns']/1e9 <= end for r in rows)
            intervals[name] = (start, end); counts[name] = [len(r['reply']['choices'][0]['token_ids']) for r in rows]
            checks[name+'_HTTP_peak'] = peak(rows) == (6 if name == 'isolated6' else 1)
            checks[name+'_frozen'] = all((PHASES[0], i) in replies and frozen(replies[PHASES[0], i], r) for i, r in enumerate(rows))
            before, after = [json.loads((folder/(name+'_'+edge+'.metrics.json')).read_text()) for edge in ('before', 'after')]
            for record in (before, after):
                assert parse_metrics(record['raw']) == record['metrics']
                preemptions = [v for k, v in record['metrics'].items() if k.startswith('vllm:num_preemptions_total{')]
                assert preemptions and all(v == 0 for v in preemptions)
            def delta(metric):
                a, b = before['metrics'], after['metrics']; keys = [k for k in b if k.startswith('vllm:'+metric+'{')]
                assert keys and all(k in a for k in keys)
                return sum(b[k]-a[k] for k in keys)
            assert delta('request_prefill_time_seconds_count') == delta('request_decode_time_seconds_count') == 6
            prefill, decode = delta('request_prefill_time_seconds_sum'), delta('request_decode_time_seconds_sum')
            assert prefill > 0 and decode > 0
            work = sum(useful_work(len(p), n) for p, n in zip(prompts, counts[name], strict=True))
            power = boards(run/'performance/boards.csv', start, end, spec['serving_gpu_uuids'])
            counters = hardware(run/'performance', start, end, spec['serving_gpu_uuids'])
            measurements[name] = dict(wall_seconds=end-start, useful_FLOPs=work,
                useful_BF16_reference_MFU_pct=100*work/((end-start)*1124100000000000),
                uncached_prefill_tokens_per_full_wall_second=sum(map(len, prompts))/(end-start),
                output_tokens_per_full_wall_second=sum(counts[name])/(end-start),
                prefill_tokens_per_summed_server_prefill_second=sum(map(len, prompts))/prefill,
                decode_queries_excluding_first_per_summed_server_decode_second=(sum(counts[name])-6)/decode,
                summed_server_prefill_seconds=prefill, summed_server_decode_seconds=decode, hardware=counters, power_energy=power)
            checks[name+'_counter_power_coverage'] = counters['all_six_DRAM_PCIe_coverage_passed'] and power['min_power_coverage'] >= .995
            steps = [r for r in read(run/'request_pipeline_steps.jsonl') if r['phase'] == name and r['total_tokens']]
            checks[name+'_scheduler'] = bool(steps) and all(r['isolated'] == (name == 'isolated6') and
                r['token_budget'] == 1024 and 0 < r['total_tokens'] <= 1024 and len(r['scheduled']) == 1 and r['pipeline_batches'] == 7 for r in steps)
            if name == 'isolated6':
                checks['actual_concurrent_running_requests'] = bool(steps) and max(r['running'] for r in steps) >= 2
        report.update(checks=checks, measurements=measurements, generated_token_counts=counts,
            natural_reply_at_least512_tokens_observed=any(n >= 512 for n in counts.get('isolated6', [])))
        expected = {(p, i) for p in PHASES for i in range(6)}
        assert calls.keys() == replies.keys() == expected and len(intervals) == 3, 'Incomplete three-phase natural replay'
        assert all(intervals[a][1] <= intervals[b][0] for a, b in zip(PHASES, PHASES[1:]))
        for name in ('before', 'after'):
            workers = json.loads((folder/(name+'.json')).read_text())['results']
            verify_policy(workers); verify_placement(workers, spec['pp_layer_partition'])
        actual = json.loads((folder/'actual_workers.json').read_text())
        assert len(actual) == 6 and {(r['rank'], r['uuid']) for r in actual} == set(enumerate(spec['serving_gpu_uuids']))
        assert all(r['name'] == 'VLLM::Worker_PP'+str(r['rank']) for r in actual)
        for name in ('gb20x', 'ad10x'):
            command = json.loads((run/'performance'/(name+'.command.json')).read_text())
            assert '--duration=1100' in command
        start, end = intervals['serial_before'][0], intervals['serial_after'][1]
        report['device_provenance'] = device_provenance(job, run, spec, start, end, measurements['isolated6']['hardware'])
        report['collector_closure'] = collector_closure(run/'performance')
        whole = json.loads((job/'whole_job_window.json').read_text())
        assert whole['start_monotonic'] < start < end < whole['end_monotonic']
        report['whole_cold_model_seconds'] = whole['end_monotonic']-whole['start_monotonic']
        report['whole_cold_model_power_energy'] = boards(job/'whole_job_boards.csv', whole['start_monotonic'], whole['end_monotonic'], spec['serving_gpu_uuids'])
        assert report['whole_cold_model_power_energy']['min_power_coverage'] >= .995
        code = '''import ast,hashlib,json,pathlib
records=[]
for path in sorted(pathlib.Path('/cache').rglob('*.py')):
 if path.is_symlink() or path.stat().st_size>4*1024**2: continue
 try: tree=ast.parse(path.read_text())
 except (SyntaxError,UnicodeError): continue
 flags=[v.value for d in ast.walk(tree) if isinstance(d,ast.Dict) for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value=='enable_fp_fusion' and isinstance(v,ast.Constant)]
 if flags: records.append(dict(relative=str(path.relative_to('/cache')),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),enable_fp_fusion=flags))
assert records and all(v is False for r in records for v in r['enable_fp_fusion'])
print(json.dumps(records))
'''
        command = ['docker', 'run', '--rm', '--read-only', '--network', 'none', '--cpus', '1', '--memory', '256m',
            '--mount', 'type=bind,src='+str(run/'cache/vllm')+',dst=/cache,readonly', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
            '-e', 'CUDA_VISIBLE_DEVICES=', '--entrypoint', '/usr/bin/python3', spec['image_id'], '-B', '-c', code]
        report['generated_policy_sources'] = json.loads(subprocess.check_output(command, text=True, timeout=45))
        summary = json.loads((run/'summary.json').read_text())
        assert summary['generated_token_counts'] == counts
        checks['all_phases_present'] = True
        report['frozen_natural_history_screen_qualified'] = receipt['exit_code'] == 0 and not receipt['timed_out'] and all(checks.values())
        if report['frozen_natural_history_screen_qualified']:
            report['conservative_gain'] = min(measurements[n]['wall_seconds'] for n in ('serial_before', 'serial_after'))/measurements['isolated6']['wall_seconds']
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
    report['source_sha256'] = {str(p):sha(p) for p in (source, job/'job.json', job/'receipt.json', specpath)}
    if run is not None:
        report['run'] = str(run)
        for p in list((run/'natural_pipeline').glob('*.json*'))+[run/'request_pipeline_steps.jsonl', job/'whole_job_window.json', job/'whole_job_boards.csv']:
            if p.is_file():
                report['source_sha256'][str(p)] = sha(p)
    if receipt['exit_code'] != 0:
        report['failure_log_tail'] = '\n'.join((job/'log.txt').read_text().splitlines()[-24:])
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job, HERE.parent/'natural_pipeline_v1/queue')
    if run is not None:
        retain(run, HERE.parent/'natural_pipeline_v1/run')
    save(HERE/'natural_pipeline_closed_audit_v1.json', report)
    print(json.dumps({k:report.get(k) for k in ('closed', 'observed_responses', 'frozen_natural_history_screen_qualified',
        'natural_reply_at_least512_tokens_observed', 'conservative_gain', 'audit_failure')}))


if __name__ == '__main__':
    audit()
