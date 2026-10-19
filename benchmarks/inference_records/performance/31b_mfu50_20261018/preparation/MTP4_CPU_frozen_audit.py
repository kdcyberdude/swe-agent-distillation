"""Independent same-engine transport closure; retain failures and partial replies."""
import json
from pathlib import Path

from prepare_partition import sha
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


from inference_adk_31b_mtp4_native import validate_runtime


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
            assert row['isolated'] is True and row['speculative'] is True and row['pipeline_batches'] == 7 and row['token_budget'] == 1024
            assert len(row['scheduled']) == 1 and row['total_tokens'] == sum(row['scheduled'].values())
            key, n = next(iter(row['scheduled'].items()))
            match = [i for p, i in prefixes.items() if key.startswith(p)]
            assert len(match) == 1 and 0 < n <= 1024
            i = match[0]
            if counts[i] < len(prompts[i]):
                assert n <= len(prompts[i])-counts[i]
                chunks[i].append((counts[i], n))
            else:
                assert 1 <= n <= 5
            counts[i] += n
        assert all(sum(n for _, n in chunks[i]) == len(prompts[i]) for i in range(6))
        signatures[phase] = chunks
    return dict(verified=len(signatures) == 3 and all(v == signatures['serial_before'] for v in signatures.values()),
                singleton_model_batches=True, independently_reconstructed_prefill_chunks=signatures)


def analyze_native(job, run, spec):
    receipt = json.loads((job/'receipt.json').read_text())
    report = dict(closed=True, receipt=receipt, qualified=False, short_CPU_transport_screen_qualified=False,
        numerical_and_protocol_qualified=False, promoted=False,
        full_quality_qualified=False, sustained_50pct_qualified=False, native_agent_SWE_final_goal_satisfied=False,
        scope='Same native MTP4 engine: concurrent6 native/CPU/native natural2048 SWE-history replay. '
              'This subsection covers frozen histories; gated120s actors are reported separately. No task-quality/useful32K/600s qualification. Failed gates keep raw timings unqualified.')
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
            checks[phase+'_HTTP_admission'] = peak(rows) == 6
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
                accepted_decode_tokens_excluding_first_per_summed_server_decode_second=(sum(counts)-6)/decode,
                hardware=counters, power_energy=power)
        report.update(checks=checks, measurements=measurements, first_divergence_diagnostics=differences)
        runtime = [json.loads((run/'mtp_isolated'/(edge+'_runtime.json')).read_text())['results'] for edge in ('before','after')]
        for edge, rows in zip(('before','after'), runtime, strict=True): validate_runtime(rows, after=edge == 'after')
        report['native_MTP4_runtime_verified'] = True
        report['geometry_proof'] = geometry(prompts, responses, read(run/'request_pipeline_steps.jsonl'))
        checks['native_MTP4'] = True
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
            checks[p+'_frozen'] and checks[p+'_HTTP_admission'] for p in PHASES) and checks['native_MTP4'] and checks['geometry']
        whole = json.loads((job/'whole_job_window.json').read_text())
        report['whole_cold_model_seconds'] = whole['end_monotonic']-whole['start_monotonic']
        report['whole_cold_model_power_energy'] = boards(job/'whole_job_boards.csv', whole['start_monotonic'], whole['end_monotonic'], spec['serving_gpu_uuids'])
        checks['whole_power_coverage'] = report['whole_cold_model_power_energy']['min_power_coverage'] >= .995
        report['short_CPU_transport_screen_qualified'] = receipt['exit_code'] == 0 and not receipt['timed_out'] and all(checks.values())
        if report['short_CPU_transport_screen_qualified']:
            report['conservative_gain'] = min(measurements[p]['wall_seconds'] for p in ('serial_before', 'serial_after'))/measurements['isolated6']['wall_seconds']
        report['qualified'] = report['short_CPU_transport_screen_qualified']
        return report
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
        return report
