"""Closed-only CPU readout of the distinct LongBench E2B sustained900 cohort."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT/'benchmarks/training_perf/research'
LABEL = 'rl32k-longbench-small-sustained900-v8'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
OUTPUT = HERE/'baseline32k-foreign-LongBench-small-sustained900-closed-readout-v8.json'
METRICS = HERE/'rl32k_extra_models_20261012/readout_v2/metrics.py'
METRICS_SHA256 = '91e28e6b09c2b40b1274b0989e0573b2c85f91577dbb427cdd979dc5e8441770'
ADMISSION = HERE/'rl32k_baseline_audit_20261012/small_sustained900_admitted_v8.json'
MAX_JSON = 64*2**20
MAX_PM = 128*2**20


class NotClosed(RuntimeError):
    pass


def signature(path):
    value = path.stat()
    return {key: getattr(value, key) for key in
            ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')}


def pin(path, limit=MAX_JSON):
    path = Path(path)
    before = signature(path)
    assert before['st_size'] <= limit, ('Metadata/source cap', str(path))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    assert signature(path) == before, ('Changed closed evidence', str(path))
    return dict(path=str(path), resolved_path=str(path.resolve()),
                bytes=before['st_size'], sha256=digest.hexdigest(), stable_stat=before)


def read(path, evidence):
    path = Path(path)
    before = signature(path)
    assert before['st_size'] <= MAX_JSON
    raw = path.read_bytes()
    assert signature(path) == before
    evidence[str(path)] = dict(path=str(path), resolved_path=str(path.resolve()),
        bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), stable_stat=before)
    return json.loads(raw)


def closed_inputs(job, evidence):
    # Refuse before opening or hashing any mutable worker/telemetry/counter result.
    receipt_path = job/'receipt.json'
    if not receipt_path.is_file():
        raise NotClosed('Queue receipt absent; no worker results were read or hashed')
    receipt = read(receipt_path, evidence)
    if receipt.get('label') != LABEL or 'exit_code' not in receipt or not receipt.get('finished_utc'):
        raise NotClosed('Queue terminal receipt not joined')
    controller = read(job/'worker/controller.json', evidence)
    if not controller.get('finished_UTC'):
        raise NotClosed('Parent has not published its terminal receipt')
    durable = Path(controller['durable_output'])
    result_path = durable/'reference.json'
    # Parse closure first; result SHA is retained only when its own closed flag is true.
    before = signature(result_path)
    assert before['st_size'] <= MAX_JSON
    raw = result_path.read_bytes()
    assert signature(result_path) == before
    result = json.loads(raw)
    if result.get('closed') is not True:
        raise NotClosed('Worker remains open; its mutable result was not hashed')
    evidence[str(result_path)] = dict(path=str(result_path), resolved_path=str(result_path.resolve()),
        bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), stable_stat=before)
    expected = controller.get('reference_receipt_sha256')
    if expected is not None:
        assert expected == evidence[str(result_path)]['sha256'], 'Parent/worker receipt mismatch'
    return receipt, controller, result, durable


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def cycle_bounds(rows, begin, stop):
    selected = [r for r in rows if r['end_ns'] > begin and r['start_ns'] < stop]
    inside = [r for r in selected if r['start_ns'] >= begin and r['end_ns'] <= stop]
    result = dict(cycles_intersecting=len(selected), complete_cycles_inside=len(inside),
        crossing_steps=[r['step'] for r in selected if r not in inside],
        audited_genuine_updates_inside_lower_bound=sum(r.get('actual_update') is True for r in inside))
    for field in ('generated_tokens', 'learner_prompt_tokens', 'learner_completion_tokens'):
        lower = sum(r[field] for r in inside) if all(finite(r.get(field)) for r in inside) else None
        upper = sum(r[field] for r in selected) if all(finite(r.get(field)) for r in selected) else None
        result[field] = dict(complete_cycle_lower_bound=lower,
            intersecting_observed_cycles_upper_bound=upper,
            true_window_token_count=None,
            scope='Whole observed cycle counts only; no uniform token interpolation across boundaries')
    return result


def phase_brackets(result):
    phases = {}
    for name in ('generation', 'rollouts', 'training_calls', 'loss_inputs', 'rewards'):
        rows = result.get(name, [])
        durations = [r.get('host_call_seconds', r.get('seconds')) for r in rows]
        durations = [x for x in durations if finite(x)]
        phases[name] = dict(rows=len(rows), summed_host_call_seconds=sum(durations),
            first_started_UTC=next((r.get('started_UTC') for r in rows if r.get('started_UTC')), None),
            last_closed_UTC=next((r.get('closed_UTC') for r in reversed(rows) if r.get('closed_UTC')), None),
            timing_scope='Nested original host-call brackets; categories overlap and must not be added',
            exact_monotonic_window_attribution=None)
    return phases


def window_learning(cycles, steps, begin, stop):
    by_step = {r['step']: r for r in steps}
    assert len(by_step) == len(steps), 'Duplicate native callback identity'
    selected = [r for r in cycles if r['end_ns'] > begin and r['start_ns'] < stop]
    joined = [(r, by_step.get(r['step'])) for r in selected]
    assert all(step is not None for _, step in joined), 'Missing native callback/cycle join'
    inside = [(cycle, step) for cycle, step in joined
              if begin <= cycle['end_ns'] <= stop]
    nonzero = sum(step.get('actual_nonzero_GRPO_signal') is True for _, step in joined)
    zero = sum(step.get('actual_nonzero_GRPO_signal') is False for _, step in joined)
    unknown = len(joined)-nonzero-zero
    genuine = sum(step.get('genuine_effective_update') is True for _, step in inside)
    zero_flops = [cycle.get('learner_core_matrix_FLOPs') for cycle, step in joined
                  if step.get('actual_nonzero_GRPO_signal') is False]
    decision = ('FAIL_NO_NONZERO_SIGNAL_IN_OBSERVED_CYCLES' if joined and zero == len(joined)
                else 'AUDITED_UPDATE_COMPLETION_LOWER_BOUND_OBSERVED' if genuine
                else 'UNKNOWN_NO_AUDITED_UPDATE_COMPLETION_WITHIN_WINDOW')
    return dict(native_callback_step_ids=[r['step'] for r in selected],
        cycles_with_nonzero_signal=nonzero, cycles_with_zero_signal=zero,
        cycles_with_unknown_signal=unknown,
        audited_genuine_update_completion_lower_bound=genuine,
        audited_genuine_updates_in_crossing_cycles=sum(step.get('genuine_effective_update') is True
            for cycle, step in joined if cycle['end_ns'] > stop),
        actual_parameter_delta_unknown_callbacks=sum(step.get('genuine_effective_update') is None
            for _, step in joined),
        source_estimated_learner_FLOPs_on_zero_signal_cycles=sum(zero_flops)
            if all(finite(x) for x in zero_flops) else None,
        exact_nonzero_loss_call_count_within_window=None,
        exact_zero_advantage_optimizer_skip_count=None,
        decision=decision, useful_learner_update_MFU_qualified=False,
        scope='Join measurement cycle step ID to its original native optimizer callback. '
              'Do not borrow prewindow warmup updates. Loss-call timestamps lack exact monotonic '
              'window brackets; zero-signal arithmetic remains raw estimated work, not verified learning.')


def main(job, output):
    began = time.monotonic()
    assert not output.exists(), 'Append-only output already exists'
    evidence = {}
    receipt, controller, result, durable = closed_inputs(job, evidence)
    queued = read(job/'job.json', evidence)
    launch = read(job/'launch.json', evidence)
    admission = read(ADMISSION, evidence)
    assert queued['label'] == launch.get('label', LABEL) == admission['queue_label'] == LABEL
    assert queued['kind'] == 'performance' and queued['gpus'] == launch['gpus'] == list(range(6))
    assert launch['job_sha256'] == evidence[str(job/'job.json')]['sha256']
    assert queued['source_sha256'] == launch['source_sha256']
    assert launch['boot_id'] == admission['boot_id']
    assert controller.get('root_admission_sha256') == evidence[str(ADMISSION)]['sha256']
    ingress = controller['queue_ingress']
    assert ingress['actual_launch_pid'] == launch['pid']
    assert ingress['job_sha256'] == launch['job_sha256']
    assert ingress['all_requested_locks_held'] is True and ingress['requested_lock_count'] == 7
    assert launch['uuids'] == admission['reserved_GPU_UUIDs']
    source_checks = []
    for name, digest in queued['source_sha256'].items():
        path = Path(name)
        assert path.suffix not in ('.safetensors', '.pt', '.pth', '.bin'), 'No tensor payload source reads'
        value = pin(path)
        assert value['sha256'] == digest, ('Queue source changed', name)
        evidence[name] = value
        source_checks.append(name)
    for key in ('copied_runtime_receipt',):
        if admission.get(key):
            read(Path(admission[key]), evidence)
    value = pin(METRICS)
    assert value['sha256'] == METRICS_SHA256, 'Frozen pure accounting helper changed'
    evidence[str(METRICS)] = value
    module_spec = importlib.util.spec_from_file_location('_foreign_closed_metrics', METRICS)
    metrics = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(metrics)
    cycles = metrics.cycles_from_result(result)
    measured = result.get('measurement', {})
    window = result.get('sustained_window', {})
    start, end = window.get('start_ns'), window.get('end_ns')
    valid_window = type(start) is int and type(end) is int and end-start == 900_000_000_000
    observed_end = window.get('observed_end_ns')
    complete = bool(valid_window and type(observed_end) is int and observed_end >= end
                    and window.get('complete_interval_observed') is True)
    if valid_window:
        assert measured.get('begin', {}).get('start_ns') == start, 'Worker measurement epochs differ'
    windows = []
    if valid_window:
        windows = [(f'minute_{i+1:02d}', start+i*60_000_000_000, start+(i+1)*60_000_000_000) for i in range(15)]
        windows += [('first_600_seconds', start, start+600_000_000_000), ('declared_900_seconds', start, end)]
        if cycles:
            windows += [('all_completed_crossing_cycles', start, cycles[-1]['end_ns'])]
    report = []
    for name, begin, stop in windows:
        item = dict(name=name, start_ns=begin, end_ns=stop, seconds=(stop-begin)/1e9,
            interval_observed=type(observed_end) is int and observed_end >= stop,
            complete_cycle_counts=cycle_bounds(cycles, begin, stop),
            learning_evidence=window_learning(cycles, result.get('steps', []), begin, stop),
            source_estimated_core_matrix_MFU=metrics.cycle_window(cycles, begin, stop),
            qualified_useful_FLOPs=None, qualified_useful_MFU_active=None,
            qualified_useful_MFU_reserved_six=None, PM20_by_physical_GPU={}, board_energy_by_physical_GPU={})
        report.append(item)
    telemetry = job/'worker/telemetry.csv'
    if telemetry.is_file():
        before = signature(telemetry)
        assert before['st_size'] <= MAX_PM
        devices = metrics.read_nvml(telemetry)
        evidence[str(telemetry)] = pin(telemetry, MAX_PM)
        assert signature(telemetry) == before
        for item in report:
            for i, uuid in enumerate(metrics.UUIDS):
                energy = metrics.energy_window(devices.get(uuid, []), item['start_ns'], item['end_ns'])
                if energy:
                    # NVML energy query occurs after the timestamp and has no enclosing query bracket.
                    energy['raw_observed_counter_increment_lower_J'] = energy.pop('counter_energy_lower_J')
                    energy['raw_observed_counter_increment_upper_J'] = energy.pop('counter_energy_upper_observed_J')
                    energy.update(true_window_energy_lower_J=None, true_window_energy_upper_J=None,
                        energy_query_time_brackets=None,
                        scope='Sampled board energy estimate with stated coverage; timestamp precedes unbracketed NVML energy query. Observed timestamp increments are not strict true-query-time bounds. Background graphics included.')
                item['board_energy_by_physical_GPU'][str(i)] = dict(uuid=uuid, values=energy)
    counters = controller.get('byte_counters', {})
    counter_closed = counters.get('closed') is True and counters.get('started') is True
    counter_dir = Path(counters['output']) if counters.get('output') else None
    for i, uuid in enumerate(metrics.UUIDS):
        capture = counter_dir/('gpu'+str(i))/'capture.jsonl' if counter_dir else None
        error, parsed = None, None
        if counter_closed and capture is not None and capture.is_file():
            try:
                before = signature(capture)
                assert before['st_size'] <= MAX_PM
                parsed = metrics.read_pm(capture)
                evidence[str(capture)] = pin(capture, MAX_PM)
                assert signature(capture) == before
                target = parsed.get('target') or {}
                if parsed.get('finalized'):
                    assert target['physical_index'] == i and target['uuid'] == uuid
            except Exception as failure:
                error = type(failure).__name__+': '+str(failure)[:1024]
                parsed = None
        else:
            error = 'Missing closed collector/metadata; never substitute zero bytes'
        for item in report:
            item['PM20_by_physical_GPU'][str(i)] = dict(uuid=uuid,
                finalized=bool(parsed and parsed.get('finalized')),
                values=metrics.byte_window(parsed, item['start_ns'], item['end_ns']) if parsed else None,
                clock_mapping=parsed.get('mapping') if parsed else None,
                error=error or (parsed.get('reason') if parsed else None),
                scope='Device-wide finalized observed byte intervals; rate clipping is a uniform-within-sample estimate. Uncovered bytes have unknown upper bound; PCIe counter bytes are not proved physical wire efficiency.')
    steps = result.get('steps', [])
    losses = result.get('loss_inputs', [])
    groups = result.get('reward_groups', [])
    start_step = window.get('start_global_step')
    prewindow = [r for r in steps if type(start_step) is int and r['step'] <= start_step]
    occupancy = [r for call in result.get('sequence_occupancy', []) for r in call.get('rows', [])]
    result_summary = dict(closed=True, worker_passed=result.get('passed'), parent_passed=controller.get('passed'),
        queue_exit_code=receipt['exit_code'], queue_reason=receipt.get('reason'), queue_wall_seconds=receipt.get('wall_seconds'),
        worker_seconds=result.get('seconds'), parent_seconds=controller.get('seconds'),
        actual_optimizer_callbacks=len(steps), recorded_global_step=result.get('actual_global_step'),
        audited_genuine_update_lower_bound=sum(r.get('genuine_effective_update') is True for r in steps),
        recorded_verified_genuine_updates=result.get('verified_genuine_GRPO_updates'),
        prewindow_audited_genuine_update_lower_bound=sum(r.get('genuine_effective_update') is True for r in prewindow),
        prewindow_callback_step_ids=[r['step'] for r in prewindow],
        declared_900_learning_evidence=window_learning(cycles, steps, start, end) if valid_window else None,
        callbacks_with_unknown_parameter_delta=sum(r.get('genuine_effective_update') is None for r in steps),
        zero_advantage_loss_rows=sum(r.get('coverage_known') is True and r.get('nonzero_advantages') is False for r in losses),
        zero_signal_callbacks=sum(r.get('actual_nonzero_GRPO_signal') is False for r in steps),
        native_zero_advantage_optimizer_skips=None,
        skip_scope='A zero-advantage loss row is not proof the native optimizer call was skipped; no explicit skip ledger exists.',
        reward_groups=len(groups), zero_std_groups=sum(r.get('population_std') == 0 for r in groups),
        nonzero_std_groups=sum(finite(r.get('population_std')) and r['population_std'] > 0 for r in groups),
        reward_components=sorted({k for r in groups for k in r.get('components', {})}),
        observed_prompt_token_range=[min(r['prompt_tokens'] for r in occupancy), max(r['prompt_tokens'] for r in occupancy)] if occupancy else None,
        observed_combined_token_range=[min(r['prompt_tokens']+r['completion_tokens'] for r in occupancy), max(r['prompt_tokens']+r['completion_tokens'] for r in occupancy)] if occupancy else None,
        occupancy_rows=len(occupancy), generation_slots_not_EOS_filtered=sum(r.get('output_token_slots', 0) for r in result.get('generation', [])),
        learner_active_completion_mask_tokens=sum(r.get('active_completion_tokens') or 0 for r in losses),
        worker_error=result.get('error'), parent_error=controller.get('error'),
        owned_consumer_removed=controller.get('owned_consumer_removed'), cleanup_error=controller.get('cleanup_error'))
    data = dict(schema='baseline32k_foreign_LongBench_small_sustained900_closed_readout_v8',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status='CLOSED_EVIDENCE_READOUT', readout_join_passed=True, evidence=evidence,
        source_join=dict(exact_job_launch_source_pins=len(source_checks), all_matched=True, boot_id=launch['boot_id']),
        cohort=dict(model='Local Gemma4 E2B; new SM120 compute GPUs0,1, reserve0–5',
            objective='Distinct LongBench-v2 MCQA throughput slice; not official evaluation, matrix GRPO or native SWE',
            dataset_contract=admission['dataset_contract'], actual_config=result.get('effective_GRPOConfig_after_trainer'),
            dataset_identity_expected_sha256=admission.get('external_input_sha256'),
            dataset_identity_scope='Expected pinned dataset and original controller verification retained; reader does not reload document payload',
            attention_backend=admission.get('attention_backend')),
        actual_summary=result_summary, phases=phase_brackets(result), sustained_window=window,
        retained_runtime_identity=result.get('runtime_identity'),
        declared_900_interval_complete=complete, measured_cycle_count=len(cycles),
        completed_cycle_span_seconds=(cycles[-1]['end_ns']-cycles[0]['start_ns'])/1e9 if cycles else None,
        crossing_cycle_overshoot_seconds=(cycles[-1]['end_ns']-end)/1e9 if cycles and valid_window else None,
        measurement_architecture_estimate=measured.get('architecture'),
        measurement_scoring_pass_estimate=measured.get('scoring_passes'), windows=report,
        qualification=dict(useful_FLOP_pass_query_cache_ledger_present=False, MFU=None,
            exact_energy_query_brackets=False, physical_wire_bandwidth=None,
            speed_to_equivalent_quality=None, broader_convergence=False),
        limitations=['Core-matrix MFU uses source-estimated geometry, not executed useful-pass/query/cache ledger. No dense6N substitution or busy-percent MFU.',
            'Cycle-boundary MFU prorating assumes uniform work within each whole cycle; exact minute useful FLOPs remain unknown.',
            'Warmup genuine updates are separated from900s-window callbacks. Source-estimated learner work on zero-signal cycles cannot qualify useful learner/update MFU.',
            'Reference/current/old-policy/replay/head identities and actual valid KV extents require executed tags; known architecture alone cannot qualify numerator.',
            'Token bounds credit whole contained cycles only; no uniform allocation of generated or learner tokens across straddled boundaries.',
            'Host phase categories nest; original brackets are retained separately and cannot be summed into cycle time.',
            'Board energy and PM bytes include declared graphics/background device work. Sampling coverage, common-clock anchor envelope and unknown edges are explicit.',
            'Zero variance/zero signal are retained. Global step or optimizer invocation alone is not a genuine parameter update.'],
        reader=dict(source=pin(Path(__file__)), metrics_source_sha256=evidence[str(METRICS)]['sha256'],
            CPU=45, address_space_limit_bytes=2*2**30, metadata_per_file_limit_bytes=MAX_JSON,
            PM_metadata_per_file_limit_bytes=MAX_PM, no_framework_GPU_Docker_queue_calls=True,
            seconds=time.monotonic()-began))
    raw = (json.dumps(data, indent=2, allow_nan=False)+'\n').encode()
    assert len(raw) <= 8*2**20, 'Compact readout cap'
    with output.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(dict(path=str(output), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
        declared_900_interval_complete=complete, native_worker_passed=result.get('passed'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--read', action='store_true')
    parser.add_argument('--job', type=Path, default=JOB)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.read:
        print('{"default_off":true,"mutable_results_read_or_hashed":false}')
    else:
        try:
            main(args.job, args.output)
        except NotClosed as error:
            print(json.dumps(dict(status='WAITING_FOR_QUEUE_AND_WORKER_CLOSURE', reason=str(error))))
            raise SystemExit(75)
