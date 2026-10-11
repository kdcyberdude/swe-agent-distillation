"""Default-off original six-GPU PM controller with one-update observer validation."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'baseline32k-large-SFT600-observer-worker-v1.py'
spec = importlib.util.spec_from_file_location('private_native_SFT600_controller', HERE / 'baseline32k-large-sft-sustained-controller-v1.py')
native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
spec = importlib.util.spec_from_file_location('private_native_SFT600_observer_worker', WORKER)
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


def validate_observer_outputs(output, results, plan):
    records = []
    common = None
    for rank in range(6):
        path = output / f'rank{rank}.SFT600-observer.json'
        worker.require(path.is_file() and path.stat().st_size <= 4 * 2**20, 'Bounded observer scalar receipt')
        value = worker.native.json.loads(path.read_text())
        worker.require(value['stage'] == worker.STAGE and value['capacity_screen_completed'] is True
                       and value['capture_complete'] is False and value['run_failed'] is False
                       and value['ingress'] is not None, 'One-update capacity screen is not600qualification')
        ingress = value['ingress']
        clock = (ingress['attempt_id'], ingress['common_start_ns'], ingress['common_start_UTC_ns'])
        common = clock if common is None else common
        worker.require(clock == common and clock[0] == plan['root_admission']['attempt_id']
                       and value['rank'] == rank and value['gpu_UUIDs'] == plan['GPU_UUIDs'],
                       'All6 actual common post-warmup host clock')
        useful = [row for row in value['records'] if row['phase'] != 'replay']
        replay = [row for row in value['records'] if row['phase'] == 'replay']
        group = [row for row in useful if row['unit'].startswith('large_native_layers_')]
        worker.require(len(group) == 30 and sum(row['phase'] == 'forward' for row in group) == 15
                       and sum(row['phase'] == 'backward' for row in group) == 15
                       and all(row['completed'] and row['useful_flops'] is not None for row in useful)
                       and len(replay) == 15 and all(row['useful_flops'] == 0 for row in replay)
                       and value['capture_disabled'] is False,
                       'Actual complete15 initial groups/15 native VJPs and bounded observer capture')
        worker.require(len(results[rank]['rows']) == 2 and results[rank]['rows'][1]['optimizer_step'] == 1,
                       'Original reset warmup plus one real measured Adam update')
        native_result = worker.read(output / f'rank{rank}.result.json')
        chunks = (results[rank]['rows'][1]['target_tokens'] + 127) // 128
        heads = [row for row in useful if row['unit'] == 'large_original_selected_head_chunk']
        worker.require(len(heads) == 2 * chunks and sum(row['phase'] == 'forward' for row in heads) == chunks
                       and sum(row['phase'] == 'backward' for row in heads) == chunks
                       and len(value['records']) == 45 + 2 * chunks
                       and native_result['optimizer_steps'] == 1 and native_result['raw_gathers'] == 240
                       and native_result['all220_LoRA_gradients'] is True and native_result['cleanup_complete'] is True
                       and sum(row['useful_flops'] for row in useful) ==
                           native_result['arithmetic']['useful_model_training_flops_estimate'],
                       'Original selected-head coverage/220 gradients/240 gathers/cleanup and useful-estimate conservation')
        records.append(dict(rank=rank, common_start_ns=common[1], records=len(value['records']),
                            ingress_wait_ns=ingress['local_ingress_wait_ns']))
    return records


edits = [
    ("'1280', str(capture)", "'600', str(capture)", 1),
    ("'Profiled600s baseline; counter overhead unmeasured'", "'Original warmup plus one-update native observer capacity screen; overhead unqualified'", 1),
    ("'Trainer failed before600s completion'", "'Trainer failed before native observer capacity-screen completion'", 1),
    ("len(set(count)) == 1 and count[0] >= 2", "len(set(count)) == 1 and count[0] == 1", 1),
    ("and rows[-1]['stop_monotonic_seconds'] - rows[1]['start_monotonic_seconds'] >= 600",
     "and len(rows) == 2", 1),
    ("'600 productive seconds and real Adam update count on each rank'", "'One measured native Adam update on each rank'", 1),
    ("        record.update(passed=True, updates=count[0], numerical_qualified=False, training_quality_qualified=False,\n",
     "        record['observer'] = validate_observer_outputs(output, results, plan)\n        record.update(observer_stage='capacity_one_measured_update', observer_600_qualified=False, overhead_qualified=False, passed=True, updates=count[0], numerical_qualified=False, training_quality_qualified=False,\n", 1),
]
main = worker.observer.private(native.main, None, edits, globals_override={
    'WORKER': WORKER, 'validate_observer_outputs': validate_observer_outputs})
if __name__ == '__main__':
    main()
