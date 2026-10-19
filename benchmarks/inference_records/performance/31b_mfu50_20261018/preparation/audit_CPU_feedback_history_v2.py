"""Independent same-engine transport closure; retain failures and partial replies."""
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT, HERE, sha, save
from audit_long_context_v2 import frozen, peak
from audit_natural_pipeline import useful_work
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from audit_cast_mixed_history import difference
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards, hardware

PHASES = ('serial_before', 'isolated6', 'serial_after')


def transport_proof(changes):
    assert [r['phase'] for r in changes] == list(PHASES)
    for enabled, phase in zip((False, True, False), changes, strict=True):
        rows = phase['results']
        assert len(rows) == 6 and {r['rank'] for r in rows} == set(range(6))
        assert all(r['handler'] == 'CPUFeedbackHandler' and r['enabled'] is enabled
                   and r['pending_cpu_receives'] == 0 for r in rows)
    before = {r['rank']:r['counts'] for r in changes[1]['results']}
    after = {r['rank']:r['counts'] for r in changes[2]['results']}
    assert all(not r['cpu_sent'] and not r['cpu_received'] and not r['cpu_consumed'] for r in before.values())
    sent = after[5]['cpu_sent']
    assert sent > 0 and before[5]['native_sent'] > 0
    for rank in range(5):
        assert before[rank]['native_received'] == before[5]['native_sent']
        assert after[rank]['cpu_received'] == after[rank]['cpu_consumed'] == sent
    assert all(after[r]['native_sent'] == before[r]['native_sent'] and
               after[r]['native_received'] == before[r]['native_received'] for r in range(6))
    return dict(verified=True, CPU_transfers=sent, original_messages_per_transfer=2,
                all_five_receivers_consumed_each_CPU_transfer=True, native_phase_routing_verified=True)


def geometry(prompts, responses, steps):
    signatures = {}
    for phase in PHASES:
        replies = [r for r in responses if r['phase'] == phase]
        if len(replies) != 6:
            continue
        prefixes = {r['reply']['id']+'-0-':r['session'] for r in replies}
        counts, chunks = {i:0 for i in range(6)}, {i:[] for i in range(6)}
        for row in steps:
            if row['phase'] != phase or not row['total_tokens']:
                continue
            assert row['isolated'] is False and row['pipeline_batches'] == 7 and row['token_budget'] == 1024
            assert len(row['scheduled']) == 1 and row['total_tokens'] == sum(row['scheduled'].values())
            key, n = next(iter(row['scheduled'].items()))
            match = [i for p, i in prefixes.items() if key.startswith(p)]
            assert len(match) == 1 and 0 < n <= 1024
            i = match[0]
            if counts[i] < len(prompts[i]):
                assert n <= len(prompts[i])-counts[i]
                chunks[i].append((counts[i], n))
            else:
                assert n == 1
            counts[i] += n
        assert all(sum(n for _, n in chunks[i]) == len(prompts[i]) for i in range(6))
        signatures[phase] = chunks
    return dict(verified=len(signatures) == 3 and all(v == signatures['serial_before'] for v in signatures.values()),
                singleton_model_batches=True, independently_reconstructed_prefill_chunks=signatures)


def audit():
    source = Path(__file__).resolve()
    archive = HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists(): assert archive.read_bytes() == source.read_bytes()
    else: archive.write_bytes(source.read_bytes())
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-CPU-feedback-history-20261019-v2'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False, pending=True)))
        return
    receipt = json.loads((job/'receipt.json').read_text())
    manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    path = HERE/'CPU_feedback_history_spec_v2.json'
    assert sha(path) == manifest['source_sha256'][str(path)]
    spec = json.loads(path.read_text())
    location = job/'worker/campaign_location.json'
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report = dict(closed=True, receipt=receipt, short_transport_screen_qualified=False,
        numerical_and_protocol_qualified=False, promoted=False,
        full_quality_qualified=False, sustained_50pct_qualified=False, native_agent_SWE_final_goal_satisfied=False,
        scope='Serial native/CPU/native natural2048 SWE-history replay; historical isolated6 filename is serial. '
              'No native actor/task-quality/useful32K/600s qualification. Failed gates keep raw timings unqualified.')
    read = lambda p: list(map(json.loads, p.read_text().splitlines())) if p.exists() else []
    try:
        assert run is not None, 'No campaign location'
        folder = run/'natural_pipeline'
        requests, responses = read(folder/'requests.jsonl'), read(folder/'responses.jsonl')
        calls = {(r['phase'], r['session']):r for r in requests}
        replies = {(r['phase'], r['session']):r for r in responses}
        assert len(calls) == len(requests) and len(replies) == len(responses) and replies.keys() <= calls.keys()
        report['observed_responses'] = len(responses)
        data = json.loads(Path(spec['data']).read_text())
        assert sha(Path(spec['data'])) == spec['data_sha256']
        prompts = [s['turns'][0]['prompt_token_ids'] for s in data['sessions']]
        checks, measurements, differences = {}, {}, {}
        for key, row in replies.items():
            assert key[0] in PHASES and key[1] in range(6)
            choice, usage = row['reply']['choices'][0], row['reply']['usage']
            assert calls[key]['payload'] == dict(model=spec['overrides']['model'], prompt=prompts[key[1]],
                add_special_tokens=False, temperature=0., seed=42, max_tokens=2048, return_token_ids=True,
                return_tokens_as_token_ids=True, logprobs=5)
            assert len(row['reply']['choices']) == 1 and choice['index'] == 0 and frozen(row, row)
            assert 0 < len(choice['token_ids']) <= 2048 and choice['finish_reason'] in ('stop', 'length')
            assert usage['prompt_tokens'] == len(prompts[key[1]]) and usage['completion_tokens'] == len(choice['token_ids'])
            assert usage['prompt_tokens_details']['cached_tokens'] == 0
        for phase in PHASES:
            if not (folder/(phase+'.json')).exists(): continue
            record = json.loads((folder/(phase+'.json')).read_text())
            rows = [replies[phase, i] for i in range(6)]
            assert record['responses'] == rows
            a, b = record['start_monotonic'], record['end_monotonic']
            assert a < b and all(a <= r['before_ns']/1e9 < r['after_ns']/1e9 <= b for r in rows)
            checks[phase+'_HTTP_serial'] = peak(rows) == 1
            differences[phase] = [dict(session=i, **difference(replies['serial_before', i], r)) for i, r in enumerate(rows)]
            checks[phase+'_frozen'] = all(r['frozen_5e_4_passed'] for r in differences[phase])
            metrics = []
            for edge in ('before', 'after'):
                m = json.loads((folder/(phase+'_'+edge+'.metrics.json')).read_text())
                assert parse_metrics(m['raw']) == m['metrics']
                preempt = [v for k, v in m['metrics'].items() if k.startswith('vllm:num_preemptions_total{')]
                assert preempt and all(v == 0 for v in preempt)
                metrics.append(m['metrics'])
            def delta(name):
                keys = [k for k in metrics[1] if k.startswith('vllm:'+name+'{')]
                assert keys and all(k in metrics[0] for k in keys)
                return sum(metrics[1][k]-metrics[0][k] for k in keys)
            assert delta('request_prefill_time_seconds_count') == delta('request_decode_time_seconds_count') == 6
            prefill, decode = delta('request_prefill_time_seconds_sum'), delta('request_decode_time_seconds_sum')
            assert prefill > 0 and decode > 0
            counts = [len(r['reply']['choices'][0]['token_ids']) for r in rows]
            work = sum(useful_work(len(p), n) for p, n in zip(prompts, counts, strict=True))
            power = boards(run/'performance/boards.csv', a, b, spec['serving_gpu_uuids'])
            counters = hardware(run/'performance', a, b, spec['serving_gpu_uuids'])
            checks[phase+'_coverage'] = power['min_power_coverage'] >= .995 and counters['all_six_DRAM_PCIe_coverage_passed']
            measurements[phase] = dict(wall_seconds=b-a, generated_counts=counts, useful_FLOPs=work,
                useful_BF16_reference_MFU_pct=100*work/((b-a)*1124100000000000),
                uncached_prefill_tokens_per_full_wall_second=sum(map(len, prompts))/(b-a),
                output_tokens_per_full_wall_second=sum(counts)/(b-a),
                prefill_tokens_per_summed_server_prefill_second=sum(map(len, prompts))/prefill,
                decode_queries_excluding_first_per_summed_server_decode_second=(sum(counts)-6)/decode,
                hardware=counters, power_energy=power)
        report.update(checks=checks, measurements=measurements, first_divergence_diagnostics=differences)
        report['transport_proof'] = transport_proof(json.loads((run/'feedback_mode_changes.json').read_text()))
        report['geometry_proof'] = geometry(prompts, responses, read(run/'request_pipeline_steps.jsonl'))
        checks['transport'] = report['transport_proof']['verified']
        checks['geometry'] = report['geometry_proof']['verified']
        assert calls.keys() == replies.keys() == {(p, i) for p in PHASES for i in range(6)}
        for edge in ('before', 'after'):
            workers = json.loads((folder/(edge+'.json')).read_text())['results']
            verify_policy(workers)
            verify_placement(workers, spec['pp_layer_partition'])
        actual = json.loads((folder/'actual_workers.json').read_text())
        assert len(actual) == 6 and {(r['rank'], r['uuid']) for r in actual} == set(enumerate(spec['serving_gpu_uuids']))
        report['collector_closure'] = collector_closure(run/'performance')
        first, last = [json.loads((folder/(p+'.json')).read_text()) for p in ('serial_before', 'serial_after')]
        report['device_provenance'] = device_provenance(job, run, spec, first['start_monotonic'], last['end_monotonic'], measurements['isolated6']['hardware'])
        report['numerical_and_protocol_qualified'] = receipt['exit_code'] == 0 and not receipt['timed_out'] and all(
            checks[p+'_frozen'] and checks[p+'_HTTP_serial'] for p in PHASES) and checks['transport'] and checks['geometry']
        whole = json.loads((job/'whole_job_window.json').read_text())
        report['whole_cold_model_seconds'] = whole['end_monotonic']-whole['start_monotonic']
        report['whole_cold_model_power_energy'] = boards(job/'whole_job_boards.csv', whole['start_monotonic'], whole['end_monotonic'], spec['serving_gpu_uuids'])
        checks['whole_power_coverage'] = report['whole_cold_model_power_energy']['min_power_coverage'] >= .995
        report['short_transport_screen_qualified'] = receipt['exit_code'] == 0 and not receipt['timed_out'] and all(checks.values())
        if report['short_transport_screen_qualified']:
            report['conservative_gain'] = min(measurements[p]['wall_seconds'] for p in ('serial_before', 'serial_after'))/measurements['isolated6']['wall_seconds']
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
    report['source_sha256'] = {str(p):sha(p) for p in (source, path, job/'job.json', job/'receipt.json')}
    if run is not None:
        report['run'] = str(run)
        paths = list((run/'natural_pipeline').glob('*.json*')) + [run/'request_pipeline_steps.jsonl', run/'feedback_mode_changes.json']
        report['source_sha256'].update({str(p):sha(p) for p in paths if p.exists()})
    if receipt['exit_code'] != 0:
        report['failure_log_tail'] = '\n'.join((job/'log.txt').read_text().splitlines()[-30:])
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job, HERE.parent/'CPU_feedback_history_v2/queue')
    if run is not None: retain(run, HERE.parent/'CPU_feedback_history_v2/run')
    save(HERE/'CPU_feedback_history_closed_audit_v2.json', report)
    print(json.dumps({k:report.get(k) for k in ('closed', 'observed_responses', 'short_transport_screen_qualified', 'conservative_gain', 'audit_failure')}))


if __name__ == '__main__': audit()
