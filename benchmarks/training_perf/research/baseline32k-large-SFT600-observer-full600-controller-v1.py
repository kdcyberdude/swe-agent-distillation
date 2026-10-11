"""Original native600 controller; shared scalar minute reader, qualification held."""
from datetime import datetime, timezone
from pathlib import Path
capacity = __import__('baseline32k-large-SFT600-observer-controller-v1')
worker = __import__('baseline32k-large-SFT600-observer-full600-worker-v1')
reader = __import__('baseline32k-inference600-observer-v1')
HERE = Path(__file__).resolve().parent
WORKER = HERE / 'baseline32k-large-SFT600-observer-full600-worker-v1.py'


def validate_observer_outputs(output, results, plan):
    clocks, values, native_results = [], [], []
    for rank in range(6):
        path = output / f'rank{rank}.SFT600-observer.json'
        worker.require(path.is_file() and path.stat().st_size <= 4 * 2**20, 'Bounded scalar observer receipt')
        value = worker.native.json.loads(path.read_text()); ingress = value['ingress']
        worker.require(value['stage'] == worker.STAGE and value['run_failed'] is False
                       and value['rank'] == rank and value['gpu_UUIDs'] == plan['GPU_UUIDs']
                       and ingress is not None and ingress['attempt_id'] == plan['root_admission']['attempt_id'],
                       'Actual all6 native600 observer identity/ingress')
        clocks.append((ingress['common_start_ns'], ingress['common_start_UTC_ns']))
        native_result = worker.read(output / f'rank{rank}.result.json')
        updates = len(results[rank]['rows']) - 1
        worker.require(updates >= 2 and native_result['optimizer_steps'] == updates
                       and value['native_measured_updates'] == updates
                       and native_result['raw_gathers'] == 120 * (updates + 1)
                       and native_result['all220_LoRA_gradients'] is True and native_result['cleanup_complete'] is True,
                       'Original continuous Adam/finite220/120 gathers per warmup+measured pass and cleanup')
        if not value['capture_disabled']:
            useful = [row for row in value['records'] if row['phase'] != 'replay']
            groups = [row for row in useful if row['unit'].startswith('large_native_layers_')]
            heads = [row for row in useful if row['unit'] == 'large_original_selected_head_chunk']
            replays = [row for row in value['records'] if row['phase'] == 'replay']
            chunks = (results[rank]['rows'][1]['target_tokens'] + 127) // 128
            worker.require(len(groups) == 30 * updates
                           and sum(row['phase'] == 'forward' for row in groups) == 15 * updates
                           and sum(row['phase'] == 'backward' for row in groups) == 15 * updates
                           and len(heads) == 2 * chunks * updates
                           and sum(row['phase'] == 'forward' for row in heads) == chunks * updates
                           and sum(row['phase'] == 'backward' for row in heads) == chunks * updates
                           and len(replays) == 15 * updates and all(row['useful_flops'] == 0 for row in replays)
                           and len(value['records']) == (45 + 2 * chunks) * updates
                           and all(row['completed'] and row['useful_flops'] is not None for row in useful)
                           and sum(row['useful_flops'] for row in useful) ==
                               updates * native_result['arithmetic']['useful_model_training_flops_estimate'],
                           'Actual complete initial groups/VJPs/head coverage and retained useful-work conservation')
        values.append(value); native_results.append(native_result)
    worker.require(len(set(clocks)) == 1 and clocks[0][0] > 0 and clocks[0][1] > 0,
                   'Single actual rank0 post-warmup common600 clock')
    start_ns, UTC_ns = clocks[0]
    minute = reader.MinuteFlops(t0=start_ns / 1e9,
        t0_UTC=datetime.fromtimestamp(UTC_ns / 1e9, timezone.utc).isoformat(),
        geometries={}, active_gpus=list(range(6)))
    for rank, value in enumerate(values):
        for row in value['records']:
            mapped = dict(row, host_begin=row['start_ns_min'] / 1e9,
                host_completed=None if row['end_ns_max'] is None else row['end_ns_max'] / 1e9)
            minute.add_work(mapped, useful_flops=row['useful_flops'])
        if not value['capture_complete']:
            # Coverage metadata, never a fabricated kernel/event. The shared
            # reader retains earned lower bounds while every upper stays unknown.
            ordinal = max((int(row['record_id'].rsplit(':',1)[1]) for row in value['records']), default=0) + 1
            minute.add_work(dict(record_id=f'{rank}:coverage:{ordinal}', gpu=rank,
                host_begin=start_ns / 1e9, host_completed=None, stream_join_verified=False,
                time_bounds_verified=False), useful_flops=None)
    ends = [value['observed_end_ns'] for value in values]
    observed = None if any(end is None for end in ends) else min(ends) / 1e9
    result = minute.finish(observed_end=observed, capture_complete=all(value['capture_complete'] for value in values))
    result.update(scope='Original native SFT useful initial FW and actual VJP estimates only. Replay/copies/padding excluded; broad fence straddles remain bounds, uncovered common600 stays unknown.',
        observer_stage=worker.STAGE, original_native_stopping=True,
        actual_native_updates=[value['optimizer_steps'] for value in native_results],
        actual_220_gradient_and_Adam_checks=True, actual_per_pass_120_gather_checks=True,
        executed_known_matrix_FLOPs=None, excluded_known_matrix_FLOPs=None,
        numerical_qualified=False, performance_overhead_qualified=False, ten_minute_target_qualified=False,
        passive_counter_energy_join='Required after closed runtime; no counter or energy qualification here')
    return result


edits = [("        record.update(passed=True, updates=count[0], numerical_qualified=False, training_quality_qualified=False,\n",
          "        record['observer'] = validate_observer_outputs(output, results, plan)\n        record.update(observer_stage='full600', observer_600_qualified=False, overhead_qualified=False, passed=True, updates=count[0], numerical_qualified=False, training_quality_qualified=False,\n", 1)]
main = worker.observer.private(capacity.native.main, None, edits, globals_override={
    'WORKER': WORKER, 'validate_observer_outputs': validate_observer_outputs})
if __name__ == '__main__':
    main()
