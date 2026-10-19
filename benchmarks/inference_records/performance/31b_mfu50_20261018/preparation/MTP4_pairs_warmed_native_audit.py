"""Bound accepted native actor work; speculative/draft computation gets no credit."""
import json
from pathlib import Path

from prepare_partition import HERE
from audit_cast_quality import device_provenance
from inference_31b_native_bounds import bounds
from inference_31b_fixed_window import fixed_window_seconds
from inference_adk_31b_mtp4_native import validate_runtime
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_flops import coefficients
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards, hardware, metric

PEAK = 1124100000000000


def analyze_native(job, run, spec):
    read = lambda p: list(map(json.loads, p.read_text().splitlines())) if p.exists() else []
    result = json.loads((run/'summary.json').read_text())
    config = json.loads((run/'config.json').read_text())
    begin, end = result['measured_start_monotonic'], result['measured_end_monotonic']
    stored_seconds = end-begin
    seconds = fixed_window_seconds(begin, end, 600)
    assert result['native_measured_seconds'] == stored_seconds and result['budget_minutes'] == 15
    window = json.loads((run/'performance/window.json').read_text())
    assert window['warmup_seconds'] == result['warmup_seconds'] == config['measurement_warmup_seconds'] == 300
    assert result['post_warmup_measured_seconds'] == max(0, end-result['campaign_start_monotonic']-300)
    assert window['measured_seconds'] == 600
    assert fixed_window_seconds(result['campaign_start_monotonic'], end, 900) == 900
    assert (begin, end) == (window['start_monotonic'], window['end_monotonic'])
    assert result['campaign_start_monotonic']+300 == begin and window['campaign_seconds'] == 900
    assert (config['context_length'], config['compaction_tokens'], config['max_output_tokens'], config['thinking_budget']) == (32768, 24576, 16384, 4096)
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    server = json.loads((run/'server_config.json').read_text())['vllm_extra_args']
    assert server[server.index('--max-num-batched-tokens')+1] == '2048'
    assert server[server.index('--max-num-scheduled-tokens')+1] == '1024'
    assert server[server.index('--max-num-seqs')+1] == '12'
    selected = json.loads((Path(spec['prepared'])/'selected-tasks.json').read_text())['selected']
    assigned = result['assigned_tasks']
    assert [(r['task_number'], r['instance_id']) for r in assigned] == [(r['number'], r['instance_id']) for r in selected[:len(assigned)]]
    assert len({r['instance_id'] for r in assigned}) == len(assigned) and result['actor_lanes'] == 12
    assert len(read(run/'progress.jsonl')) == result['attempted']
    starts, finishes, errors = {}, {}, []
    for p in sorted((run/'episodes').glob('*/provider_calls.jsonl')):
        for row in read(p):
            key = p.parent.name+':'+str(row['call_id'])
            if row['type'] == 'start':
                assert key not in starts
                starts[key] = row
            elif row['type'] == 'finish':
                assert key not in finishes
                finishes[key] = row
            else: errors.append(dict(task=p.parent.name, **row))
    assert finishes.keys() <= starts.keys()
    ledger = coefficients(json.loads((Path(config['model_dir'])/'config.json').read_text()))
    work = bounds(starts, finishes, ledger, begin, end)
    minutes = [bounds(starts, finishes, ledger, begin+i*60, begin+(i+1)*60) for i in range(10)]
    steps = [r for r in read(run/'request_pipeline_steps.jsonl') if r['phase'] == 'MTP4_native_ADK12' and r['total_tokens'] and begin <= r['monotonic_ns']/1e9 <= end]
    assert steps and all(r['speculative'] and r['isolated'] is True and 1 <= len(r['scheduled']) <= 2 and r['token_budget'] == 1024
        and r['pipeline_batches'] == 7 and 0 < r['total_tokens'] <= 1024
        and r['total_tokens'] == sum(r['scheduled'].values()) for r in steps)
    pairs = [r for r in steps if len(r['scheduled']) == 2]
    assert pairs and all(set(r['scheduled']) <= set(r['pure_decode_request_ids']) and all(0 < n <= 5 for n in r['scheduled'].values()) for r in pairs)
    previous = json.loads((HERE/'MTP_local_bootstrap_closed_audit_v1.json').read_text())['after_runtime']
    old = next(r for r in previous if r['rank'] == 5)
    brackets = []
    for edge in ('before', 'after'):
        folder = run/'native_mtp4_lanes12'
        placement = json.loads((folder/(edge+'_placement.json')).read_text())['results']
        verify_policy(placement)
        verify_placement(placement, spec['pp_layer_partition'])
        runtime = json.loads((folder/(edge+'_runtime.json')).read_text())['results']
        validate_runtime(runtime, after=edge == 'after')
        actual = next(r for r in runtime if r['rank'] == 5)
        for name in ('native_speculator_sha256', 'native_verifier_sha256'):
            assert actual[name] == old[name]
        record = json.loads((folder/(edge+'.metrics.json')).read_text())
        assert parse_metrics(record['raw']) == record['metrics']
        preempt = [v for k, v in record['metrics'].items() if k.startswith('vllm:num_preemptions_total{')]
        assert preempt and all(v == 0 for v in preempt)
        brackets.append(record['metrics'])
    observed = [r for r in read(run/'performance/server_metrics.jsonl') if 'metrics' in r]
    for row in observed:
        assert parse_metrics(row['raw']) == row['metrics']
        preempt = [v for k,v in row['metrics'].items() if k.startswith('vllm:num_preemptions_total{')]
        assert preempt and all(v == 0 for v in preempt)
    edges = [max((r for r in observed if r['after']['monotonic_ns']/1e9 <= edge),
        key=lambda r:r['after']['monotonic_ns']) for edge in (begin,end)]
    measured_brackets = [r['metrics'] for r in edges]
    deltas = {k:metric(measured_brackets[1], k)-metric(measured_brackets[0], k) for k in (
        'spec_decode_num_drafts_total', 'spec_decode_num_draft_tokens_total', 'spec_decode_num_accepted_tokens_total')}
    drafts, proposed, accepted = [deltas[k] for k in (
        'spec_decode_num_drafts_total', 'spec_decode_num_draft_tokens_total', 'spec_decode_num_accepted_tokens_total')]
    assert drafts > 0 and 0 < proposed <= 4*drafts and 0 <= accepted <= proposed
    counters = hardware(run/'performance', begin, end, spec['serving_gpu_uuids'])
    power = boards(run/'performance/boards.csv', begin, end, spec['serving_gpu_uuids'])
    whole = json.loads((job/'whole_job_window.json').read_text())
    assert whole['start_monotonic'] < begin < end < whole['end_monotonic']
    whole_power = boards(job/'whole_job_boards.csv', whole['start_monotonic'], whole['end_monotonic'], spec['serving_gpu_uuids'])
    provenance = device_provenance(job, run, spec, begin, end, counters)
    early_errors = [r for r in errors if r.get('error') not in ('CancelledError', 'KeyboardInterrupt') or r['finished_ns']/1e9 < end-.1]
    report = dict(seconds=seconds, summary=result, useful_work=work,
        useful_BF16_reference_MFU_pct_lower=100*work['useful_FLOPs_lower']/(seconds*PEAK),
        useful_BF16_reference_MFU_pct_upper=100*work['useful_FLOPs_upper']/(seconds*PEAK),
        completed_uncached_prefill_tokens_per_full_wall_second=work['completed_uncached_prompt_tokens']/seconds,
        completed_output_tokens_per_full_wall_second=work['completed_generated_tokens']/seconds,
        one_minute_work_bounds=minutes, hardware=counters, power_energy=power, device_provenance=provenance,
        whole_cold_model_seconds=whole['end_monotonic']-whole['start_monotonic'], whole_cold_model_power_energy=whole_power,
        native_spec_metric_deltas=deltas,
        speculative_counter_snapshot_bounds=[dict(before=r['before'],after=r['after']) for r in edges],
        speculative_counter_scope='Observed server deltas at/before each fixed600s boundary; not exact client accepted work. Only original API usage earns useful FLOPs.', accepted_proposal_fraction=accepted/proposed,
        proposals_per_verification=proposed/drafts, one_plus_accepted_per_verification=1+accepted/drafts,
        maximum_actual_requests_per_model_batch=max(len(r['scheduled']) for r in steps), provider_errors=errors,
        scope='600s postwarmup native actor accepted-work bounds. Raw speculative counters may include work discarded at stop/boundaries; only completed API usage enters useful FLOPs. Different dynamic histories do not establish matched speedup, useful near32K, native task quality or the50% goal.')
    report['qualified'] = work['completed_calls'] > 0 and not early_errors and result['errors'] == 0 and (
        counters['all_six_DRAM_PCIe_coverage_passed'] and power['min_power_coverage'] >= .995 and whole_power['min_power_coverage'] >= .995)
    report['minute_windows'] = [dict(minute=i+1, work=minutes[i],
        MFU_lower_pct=100*minutes[i]['useful_FLOPs_lower']/(60*PEAK),
        MFU_upper_pct=100*minutes[i]['useful_FLOPs_upper']/(60*PEAK),
        hardware=hardware(run/'performance',begin+i*60,begin+(i+1)*60,spec['serving_gpu_uuids']),
        power_energy=boards(run/'performance/boards.csv',begin+i*60,begin+(i+1)*60,spec['serving_gpu_uuids'])) for i in range(10)]
    report['valid_600second_window'] = report['qualified'] and all(
        r['hardware']['all_six_DRAM_PCIe_coverage_passed'] and r['power_energy']['min_power_coverage'] >= .995
        for r in report['minute_windows'])
    report['native_MFU50_performance_window_qualified'] = report['valid_600second_window'] and (
        2*work['useful_FLOPs_lower'] > 600*PEAK and all(2*r['work']['useful_FLOPs_lower'] > 60*PEAK for r in report['minute_windows']))
    report['completed_combined_context_lengths'] = [r['prompt_tokens']+r['generated_tokens'] for r in work['completed_work']]
    report['qualified'] = report['valid_600second_window']
    return report
