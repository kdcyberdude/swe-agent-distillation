"""Default-off closed-only CPU reader; original operation and counter gates."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path, cap=4*2**20):
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= cap, 'Missing/oversized closed metadata: '+str(path))
    return json.loads(path.read_text())


def metric(value):
    return {name: value[name] for name in ('useful_FLOPs_lower', 'useful_FLOPs_upper',
        'MFU_pct', 'MFU_lower_pct', 'MFU_upper_pct')}


def counter_windows(directory, gpu, UUID, start):
    # Reuse the original frozen five-column/final-drain/all-anchor gates.
    import pm_pcie_calibration_readout_v1 as five
    import sft_pm_prefix_readout_v5 as strict
    path = directory/'capture.jsonl'
    require(path.stat().st_size <= 128*2**20, 'Bounded retained PM metadata')
    with path.open() as file:
        records = [json.loads(line) for line in file if line.strip()]
    samples = five.validate_raw_five(records)
    strict.capture_integrity(five.projected_dram(records))
    alignment = strict.clock_alignment(records)
    target = next(row for row in records if row['type'] == 'target')
    require(target['physical_index'] == gpu and target['uuid'] == UUID and target['period_ns'] == 20_000_000,
        'Actual original rank/UUID/20ms PM identity')
    require(sha(directory/'counter-image-before-final.bin') == sha(directory/'counter-image.bin'),
        'Actual stopped PM image unchanged')
    low, high = alignment['offset_min_cpu_minus_monotonic_ns'], alignment['offset_max_cpu_minus_monotonic_ns']
    samples = samples[1:]  # Original whole guard0 is excluded, never recovered.
    require(samples and all(b['start_cpu_ns'] >= a['end_cpu_ns'] for a, b in zip(samples, samples[1:])),
        'Actual ordered nonoverlapping samples')
    continuous = all(b['start_cpu_ns'] == a['end_cpu_ns'] for a, b in zip(samples, samples[1:]))
    windows = []
    peaks = [1792 if gpu in (0, 1, 5) else 1008, 31.50769230769231, 31.50769230769231]
    for index in range(11):
        a = start if index == 10 else start+index*60_000_000_000
        b = start+600_000_000_000 if index == 10 else a+60_000_000_000
        contained = [row for row in samples if row['start_cpu_ns']-high >= a and row['end_cpu_ns']-low <= b]
        intersecting = [row for row in samples if row['end_cpu_ns']-low > a and row['start_cpu_ns']-high < b]
        complete = continuous and samples[0]['start_cpu_ns']-low <= a and samples[-1]['end_cpu_ns']-high >= b
        lower = [math.fsum(row['metric_values_bytes'][k] for row in contained) for k in (2, 3, 4)]
        upper = [math.fsum(row['metric_values_bytes'][k] for row in intersecting) for k in (2, 3, 4)] if complete else None
        windows.append(dict(index=None if index == 10 else index, seconds=(b-a)/1e9,
            contained_samples=len(contained), straddling_or_uncertain_samples=len(intersecting)-len(contained),
            certainly_contained_sample_seconds=sum(row['end_cpu_ns']-row['start_cpu_ns'] for row in contained)/1e9,
            full_window_counter_coverage=complete, DRAM_PCIe_read_write_bytes_lower=lower,
            DRAM_PCIe_read_write_bytes_upper=upper,
            DRAM_PCIe_read_write_GB_s_lower=[count/(b-a) for count in lower],
            DRAM_PCIe_read_write_GB_s_upper=None if upper is None else [count/(b-a) for count in upper],
            DRAM_PCIe_read_write_reference_pct_lower=[100*count/(b-a)/peak for count, peak in zip(lower, peaks)],
            DRAM_PCIe_read_write_reference_pct_upper=None if upper is None else [100*count/(b-a)/peak for count, peak in zip(upper, peaks)]))
    alignment = {key: value for key, value in alignment.items() if key != 'anchor_offset_bounds_ns'}
    return dict(gpu=gpu, UUID=UUID, integrity_passed=True, windows=windows, clock_alignment=alignment,
        reference_GB_s=peaks,
        clock_model='Original all-anchor constant CUPTI CPU-minus-host offset envelope; unobserved clock jumps remain unexcluded.',
        scope='Actual device-wide complete samples, including graphics. No bytes/time interpolation, idle subtraction, cable routing or wire throughput claim.',
        capture_sha256=sha(path))


def analyze(job):
    sys.path.insert(0, str(HERE))
    controller = __import__('baseline32k-large-SFT600-observer-query600-controller-v1')
    worker = controller.worker
    job = Path(job).resolve(); output = job/'worker'; evidence = {}
    def metadata(path, cap=4*2**20):
        value = read(path, cap); evidence[str(path)] = sha(path); return value
    manifest, launch, receipt = [metadata(job/name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(receipt.get('exit_code') is not None and receipt.get('finished_utc'), 'Actual closed queue receipt required; no polling')
    require(manifest['label'] == 'baseline32k-large-SFT600-original-query600-v1'
        and manifest['gpus'] == launch['gpus'] == list(range(6))
        and launch['job_sha256'] == sha(job/'job.json') and manifest['source_sha256'] == launch['source_sha256'],
        'Actual original all6 manifest/launch/source identity')
    for name, digest in manifest['source_sha256'].items():
        require(sha(job/'sources'/digest) == digest, 'Actual retained source archive: '+name)
    AP_digest = manifest['source_sha256'][str(worker.AP)]
    plan = metadata(job/'sources'/AP_digest)
    require(plan['observer'] == worker.OBSERVER and plan['root_admission']['admitted'], 'Actual admitted query method')
    require(all(manifest['source_sha256'].get(name) == digest for name, digest in plan['source_sha256'].items()),
        'Actual admitted sources retained in original launch')
    worker.validate_plan(metadata(job/'sources'/manifest['source_sha256'][str(worker.PREP)]), plan)
    review = plan['root_admission']['review']
    require(manifest['source_sha256'][review['path']] == review['sha256'], 'Actual reviewed admission source join')
    actual_review = metadata(job/'sources'/review['sha256'])
    require(actual_review['source_review_passed'] and actual_review['root_authorized_once']
        and all(manifest['source_sha256'][p] == d for p, d in actual_review['additional_source_sha256'].items()),
        'Actual root Python endpoint closure in retained launch')
    report = dict(schema='baseline32k_large_SFT600_query600_closed_readout_v1', closed=True,
        checked_at_UTC=datetime.now(timezone.utc).isoformat(), label=job.name,
        queue_exit_code=receipt['exit_code'], queue_reason=receipt.get('reason'),
        finished_UTC=receipt['finished_utc'], wall_seconds=receipt.get('wall_seconds'),
        source_pin_count=len(manifest['source_sha256']), source_archive_join=True,
        original_recipe_qualified=False, numerical_qualified=False, training_quality_qualified=False,
        performance_gain_qualified=False, all6_observer_overhead_qualified=False,
        counter_energy_target_qualified=False, ten_minute_target_qualified=False,
        native_runtime_complete=False, observer_capture_complete=False,
        common600=None, useful_FLOPs=None, ranks=[], counters=[], counter_errors=[], failures=[])
    summary = metadata(output/'summary.json') if (output/'summary.json').is_file() else {}
    report['controller'] = {key: summary.get(key) for key in ('passed', 'error', 'reason', 'trainer_exit_code',
        'collector_exit_codes', 'peak_aggregate_trainer_rss_bytes', 'seconds')}
    if summary.get('error'):report['failures'].append(dict(scope='controller', error=summary['error']))
    for rank in range(6):
        for path in sorted(output.glob(f'rank{rank}*failure.json')):
            value = metadata(path); report['failures'].append(dict(scope='rank'+str(rank),
                path=str(path), type=value.get('type'), error=value.get('message') or value.get('error')))
    try:
        require(metadata(output/'launch.json')['plan_sha256'] == AP_digest, 'Actual torchrun admission join')
        results = [metadata(output/f'rank{rank}.json') for rank in range(6)]
        values = [metadata(output/f'rank{rank}.SFT600-observer.json') for rank in range(6)]
        for rank, (result, value) in enumerate(zip(results, values)):
            native = metadata(output/f'rank{rank}.result.json')
            width = [row['end_ns_max']-row['end_ns_min'] for row in value['records'] if row['completed']]
            witnesses = [(row[marker+'_query'], row[marker+'_record_bracket']) for row in value['records']
                if row['completed'] for marker in ('start', 'end')]
            report['ranks'].append(dict(rank=rank, UUID=plan['GPU_UUIDs'][rank],
                native_measured_updates=native['optimizer_steps'], raw_gathers=native['raw_gathers'],
                all220_gradients=native['all220_LoRA_gradients'], cleanup_complete=native['cleanup_complete'],
                ingress=value['ingress'], observed_end_ns=value['observed_end_ns'],
                capture_complete=value['capture_complete'], capture_disabled=value['capture_disabled'],
                run_failed=value['run_failed'], query_thread_stopped=value['query_thread_stopped'],
                retained_event_count=value['retained_event_count'], query_count=value['query_count'],
                capture_failure_reasons=sorted({row['reason'] for row in value['records'] if row.get('reason')}),
                phase_record_counts=dict(Counter(row['phase'] for row in value['records'])),
                max_completion_width_ns=max(width, default=None),
                max_initial_query_delay_ns=max((query['first_query_before_ns']-bracket[1]
                    for query, bracket in witnesses), default=None),
                max_query_gap_ns=max((query['maximum_query_gap_ns'] for query, _ in witnesses), default=None),
                NOT_READY_marker_count=sum(query['not_ready_count'] > 0 for query, _ in witnesses),
                peak_allocated_bytes=max(row['peak_allocated_bytes'] for row in native['phases']),
                peak_reserved_bytes=max(row['peak_reserved_bytes'] for row in native['phases']),
                warmup_loss=result['rows'][0]['global_loss_contribution'],
                measured_losses=[row['global_loss_contribution'] for row in result['rows'][1:]],
                gradient_norms=[row['adapter_grad_norm'] for row in result['rows']],
                warmup_seconds=result['rows'][0]['step_seconds'],
                measured_step_seconds=[row['step_seconds'] for row in result['rows'][1:]],
                measured_forward_seconds=[row['forward_seconds'] for row in result['rows'][1:]],
                measured_backward_seconds=[row['backward_seconds'] for row in result['rows'][1:]]))
        bounds = controller.validate_observer_outputs(output, results, plan)
        report['native_runtime_complete'] = True
        report['observer_capture_complete'] = bounds['complete600_capture']
        start = values[0]['common_start_ns']
        ends = [value['observed_end_ns'] for value in values]
        report['common600'] = dict(start_ns=start, end_ns=start+600_000_000_000,
            observed_end_ns=None if any(end is None for end in ends) else min(ends),
            actual_all6_ingress=True, ingress_waits_included=True)
        report['useful_FLOPs'] = dict(whole=metric(bounds['whole']['full_six_hardware']),
            per_GPU_whole=[metric(value) for value in bounds['per_GPU_whole']],
            windows=[dict(index=index, full_six=metric(value['full_six_hardware']),
                per_GPU=[metric(row) for row in value['per_GPU']]) for index, value in enumerate(bounds['windows'])],
            nominal_peak_TFLOPS=bounds['nominal_peak_TFLOPS'], full_six_peak_TFLOPS=bounds['full_six_peak_TFLOPS'],
            scope='Actual complete original initial FW/VJP scalar estimates. Replay/copies/padding excluded; minute straddles retain bounds, no uniform update spreading.')
        for gpu in range(6):
            try:
                report['counters'].append(counter_windows(output/'pm'/f'gpu{gpu}', gpu, plan['GPU_UUIDs'][gpu], start))
            except (ValueError, OSError, KeyError, StopIteration, AssertionError, MemoryError) as error:
                report['counter_errors'].append(dict(gpu=gpu, error=str(error) or type(error).__name__,
                    DRAM=None, PCIe=None, whole600=None, minutely=None))
        aggregate = metadata(output/'result.json') if (output/'result.json').is_file() else {}
        report['original_native_loop_energy'] = aggregate.get('measured_loop')
        report['loss_gradient_diagnostics'] = dict(global_warmup_loss=math.fsum(row['warmup_loss'] for row in report['ranks']),
            global_measured_losses=[math.fsum(row['measured_losses'][i] for row in report['ranks'])
                for i in range(len(report['ranks'][0]['measured_losses']))],
            scope='Original warmup-reset replay and measured trajectory diagnostics; no numerical or training-quality qualification.')
        report['energy_scope'] = 'Original per-rank board energy loop endpoints differ from exact common600; common600/minute joules and average watts remain unknown. Telemetry has no actual NVML-query brackets, so sampled power is not integrated into exact windows.'
    except (ValueError, OSError, KeyError, TypeError, AssertionError) as error:
        report['failures'].append(dict(scope='native_observer_join', error=str(error) or type(error).__name__))
    report['first_failure'] = report['failures'][0] if report['failures'] else None
    report['failure_order'] = 'Reader scope order, not a claim of chronological first divergence.'
    report['counter_capture_all6_integrity_passed'] = len(report['counters']) == 6
    report['common600_energy_joules'] = None; report['minutely_average_board_watts'] = None
    report['scope'] = 'Closed original baseline measurement only; no kernel/quality/gain or observer-overhead promotion. Operational exit and complete capture are separate. Missing/error/unqueried/uncovered evidence stays unknown.'
    report['evidence_sha256'] = evidence
    require(not any(name in sys.modules for name in ('torch', 'transformers', 'triton', 'pynvml', 'numpy')),
        'Offline reader imports no framework/hardware API')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.closed is None:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"AP_or_dispatch":false}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43}, 'CPU43 offline reader only')
        resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30)); signal.alarm(120)
        value = analyze(args.closed)
        if args.output:
            with args.output.open('x') as file:json.dump(value, file, indent=2, allow_nan=False); file.write('\n')
        print(json.dumps({key: value[key] for key in ('queue_exit_code', 'native_runtime_complete',
            'observer_capture_complete', 'counter_capture_all6_integrity_passed', 'first_failure', 'counter_errors')}))
