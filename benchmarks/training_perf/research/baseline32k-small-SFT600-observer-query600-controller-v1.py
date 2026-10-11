"""Original small controller with the same shared conservative600 minute reader."""
from datetime import datetime, timezone
from pathlib import Path
worker = __import__('baseline32k-small-SFT600-observer-query600-worker-v1')
origin = __import__('baseline32k-small-sft-pm-controller-v3')
reader = __import__('baseline32k-inference600-observer-v1')
WORKER = worker.ENTRY


def validate_observer_outputs(output, results, plan):
    aggregate = worker.read(output/'result.json')
    worker.require(aggregate['model'] == 'e2b' and aggregate['trajectory'] is True
        and aggregate['activation_storage'] == 'gpu' and aggregate['uuids'] == plan['GPU_UUIDs']
        and aggregate['inputs_sha256'] == plan['source_sha256'][plan['inputs']], 'Original small native recipe/input join')
    native = sorted(aggregate['per_rank'], key=lambda value: value['rank'])
    worker.require([row['rank'] for row in native] == list(range(6)), 'All6 actual native rank reports')
    values, clocks = [], []
    for rank in range(6):
        value = worker.read(output/f'rank{rank}.SFT600-observer.json')
        worker.require((output/f'rank{rank}.SFT600-observer.json').stat().st_size <= 4*2**20
            and value['stage'] == worker.STAGE and value['rank'] == rank and not value['run_failed']
            and value['gpu_UUIDs'] == plan['GPU_UUIDs'] and value['query_policy'] == worker.query.POLICY
            and value['actual_event_completion_bounds'] and (not value['capture_complete'] or value['query_thread_stopped']),
            'Actual bounded all6 query sidecar/closure identity')
        ingress = value['ingress']; rows = results[rank]['rows']; updates = len(rows)-1
        worker.require(ingress['attempt_id'] == plan['root_admission']['attempt_id'] and native[rank]['rows'] == rows
            and updates >= 2 and value['native_measured_updates'] == updates
            and [row['optimizer_step'] for row in rows[1:]] == list(range(1, updates+1))
            and rows[-1]['stop_monotonic_seconds']-rows[1]['start_monotonic_seconds'] >= 600,
            'Unchanged original continuous Adam and productive600 native stop')
        clocks.append((ingress['common_start_ns'], ingress['common_start_UTC_ns']))
        handles = [handle for row in value['records'] if row['completed'] for handle in row['event_handles']]
        worker.require(len(handles) == len(set(handles)), 'Strong distinct unrecycled actual events')
        if not value['capture_disabled']:
            events = value['records']
            worker.require(len(events) == 2*updates and all(row['completed'] and row['stream_join_verified']
                and row['time_bounds_verified'] and row['status'] == 'complete_actual_query_envelopes' for row in events)
                and sum(row['phase'] == 'forward' and row['unit'] == 'small_complete_body_and_original_head' for row in events) == updates
                and sum(row['phase'] == 'backward' and row['unit'] == 'small_complete_loss_backward' for row in events) == updates
                and sum(row['useful_flops'] for row in events) == updates*native[rank]['arithmetic']['useful_model_training_flops_estimate'],
                'Actual initial Linear input/weight flags+attention estimate conserved; complete VJP, no replay credit')
        values.append(value)
    worker.require(len(set(clocks)) == 1, 'One actual postwarmup host-store clock, no individual rank shift')
    start, UTC = clocks[0]
    minute = reader.MinuteFlops(t0=start/1e9, t0_UTC=datetime.fromtimestamp(UTC/1e9, timezone.utc).isoformat(),
        geometries={}, active_gpus=list(range(6)))
    for rank, value in enumerate(values):
        for row in value['records']:
            minute.add_work(dict(row, host_begin=row['start_ns_min']/1e9,
                host_completed=None if row['end_ns_max'] is None else row['end_ns_max']/1e9), useful_flops=row['useful_flops'])
        if not value['capture_complete']:
            ordinal = max((int(row['record_id'].rsplit(':', 1)[1]) for row in value['records']), default=0)+1
            minute.add_work(dict(record_id=f'{rank}:coverage:{ordinal}', gpu=rank, host_begin=start/1e9,
                host_completed=None, stream_join_verified=False, time_bounds_verified=False), useful_flops=None)
    ends = [value['observed_end_ns'] for value in values]
    result = minute.finish(observed_end=None if any(end is None for end in ends) else min(ends)/1e9,
        capture_complete=all(value['capture_complete'] for value in values))
    result.update(observer_stage=worker.STAGE, original_native_stopping=True, fine_shared_KV_VJP_timing='unknown',
        scope='Whole original initial FW/complete VJP useful-work estimates; replay/copies/padding excluded. Straddles remain bounds, no interpolation.',
        numerical_qualified=False, training_quality_qualified=False, performance_overhead_qualified=False, ten_minute_target_qualified=False)
    return result


main = worker.query.frozen.private(origin.main, None, [
    ('        record.update(passed=True, updates=count[0], numerical_qualified=False, training_quality_qualified=False,\n',
     "        record['observer'] = validate_observer_outputs(output, results, plan)\n        record.update(observer_stage='full600', observer_600_qualified=False, overhead_qualified=False, passed=True, updates=count[0], numerical_qualified=False, training_quality_qualified=False,\n", 1)],
    globals_override=dict(WORKER=WORKER, validate_observer_outputs=validate_observer_outputs))
if __name__ == '__main__':main()
