"""Default-off bounded six-original-batch combined controller."""
import argparse
import math
from pathlib import Path
import signal
import importlib.util

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


worker = load(HERE / (PREFIX + 'worker-v1.py'), 'private_combined_continuous_worker')
prior = load(HERE / (worker.CB + 'controller-v1.py'), 'frozen_combined_controller')
require = worker.require


def packed_volume(length):
    require(1225 <= length <= 1952, 'Every original rank sequence fits exact frozen generic core')
    local = 1024 ** 2 + (length - 1024) * (length - 1)
    global_ = 1024 ** 2 + (length - 1024) * length
    return 3200 * local + 640 * global_


def verify_combined(active, plan):
    result = worker.read(active / 'result.json')
    n = result['measured_loop']['updates']
    require((n == 6 if plan['sustained_runtime']['mode'] == 'integration' else 1 <= n <= 512)
            and len(result['per_rank']) == 6, 'Actual endpoint and all-six reports')
    c = worker.counts(n)
    raw = [worker.read(active / f'raw-resident-route-rank{rank}.json') for rank in range(6)]
    rows = [worker.read(active / f'centered-attention-update1-backward-rank{rank}.json') for rank in range(6)]
    records = [row['stats']['two_buffer_prefetch'] for row in raw]
    require(all(row['issue_ledger'] == records[0]['issue_ledger'] for row in records), 'Identical all-rank ordered gather ledger')
    for rank, (route, row, report) in enumerate(zip(raw, rows, result['per_rank'])):
        stats, record = route['stats'], records[rank]
        require(route['rank'] == rank and route['completed'] and not route['primary_failure_retained']
                and route['actual_training_updates'] == n and record['completed']
                and record['cleanup_errors'] == [] and record['slots_released'] and not record['retention_required']
                and stats['owned_raw_released'] and stats['raw_peak_bytes'] <= worker.CAP,
                'Actual all-rank raw release and exact bounded owner')
        require(stats['raw_gathers_started'] == stats['raw_gathers_returned'] == c['raw_gathers']
                and stats['owner_layer_visits'] == c['outer_entries']
                and len(record['issue_ledger']) == c['raw_gathers']
                and record['async_started'] == record['async_returned'] == c['async_gathers']
                and record['Work_wait_started'] == record['Work_wait_returned'] == c['async_gathers']
                and record['represented_byte_checks_started'] == record['represented_byte_checks_returned'] == c['raw_gathers']
                and record['slot_errors'] == 0 and record['shared_FSDP_streams_verified']
                and record['forward_only'] and record['cap_bytes_per_rank'] == worker.CAP,
                'Actual dynamic P2P counts and represented-byte/stream contract')
        protocol = stats['layer_protocol']
        require(protocol['private_VJP_calls'] == c['private_VJPs']
                and protocol['layer_forward_recompute_calls'] == c['outer_entries']
                and protocol['phases'] == [[step, phase] for step in range(n + 1) for phase in ('forward', 'backward')]
                and protocol['new_device_synchronizations_started'] == protocol['new_device_synchronizations_returned'] == 2 * c['raw_gathers']
                and protocol['FSDP_Work_waits_started'] == protocol['FSDP_Work_waits_returned']
                and protocol['cleanup_errors'] == [] and protocol['methods_and_private_class_restored']
                and protocol['prepared_alias_subclass_guard_bound_at_install'], 'Original ordered phases, private VJPs and communicator joins')
        require(row['rank'] == rank and row['training_updates_expected'] == n and row['completed_update1_export']
                and row['all_owned_class_and_flags_restored'] and not row['primary_failure_retained']
                and not row['cleanup_errors'] and len(row['manual_attention_scopes']) == 1,
                'Actual clean manual owner closure')
        scope = row['manual_attention_scopes'][0]
        expected_calls = {str(step): {'forward': {'local': 100, 'global': 20},
                                     'backward': {'local': 50, 'global': 10}} for step in range(n + 1)}
        require(scope['completed'] and scope['manual_calls'] == expected_calls
                and scope['regions_restored'] == c['manual_regions'] and scope['registry_restored']
                and scope['native_class_unchanged'] and scope['no_P_retention']
                and not scope['cleanup_errors'] and not scope['secondary_errors']
                and scope['manual_mm_ledger'] == {key: c[key] for key in ('forward_mm', 'backward_mm',
                    'FP32_output_mm', 'BF16_input_mm', 'analytic_one_key_rows', 'KV_group_adds', 'outer_KV_adds')},
                'Every warm/productive pass and original manual tensor products')
        batches = plan['original_corpus']['batches']
        lengths = [batches[0]['per_rank'][rank]['input_tokens']] + [batches[(step - 1) % 6]['per_rank'][rank]['input_tokens'] for step in range(1, n + 1)]
        volume = sum(packed_volume(length) for length in lengths)
        require(scope['packing_ledger'] == dict(forward_pack_calls=c['forward_pack_calls'],
                    backward_pack_calls=c['backward_pack_calls'], forward_packed_elements=volume, backward_packed_elements=volume)
                and scope['fused_ledger'] == dict(launches=c['fused_launches'], elements=volume // 2)
                and type(scope['incoming_fill']) is bool and scope['final_fill'] is scope['incoming_fill']
                and scope['fill_ledger'] == dict(entries=c['manual_regions'], completed=c['manual_regions'],
                    restored=c['manual_regions'], incoming=[scope['incoming_fill']] * c['manual_regions'], secondary_errors=[]),
                'Exact varying-length packing volume and every fill restoration')
        require(len(report['rows']) == n + 1 and report['sustained']['updates'] == n
                and report['sustained']['controls'] == n + 1 and report['sustained']['combined_counts'] == c,
                'Actual common-clock report cutoff includes all productive updates')
        for step, observation in enumerate(report['rows'][1:], 1):
            batch = batches[(step - 1) % 6]
            require(observation['optimizer_step'] == observation['repetition'] == step
                    and observation['batch_index'] == (step - 1) % 6 and observation['batch_sha256'] == batch['sha256'],
                    'Genuine original Adam1..N and frozen batch cycling')
    loop = result['measured_loop']
    work = sum(row['useful_model_training_flops_estimate'] for report in result['per_rank'] for row in report['rows'][1:])
    require(math.isfinite(work) and work == loop['useful_model_training_flops_estimate_total']
            and math.isclose(loop['estimated_mfu_pct_of_nominal_dense_bf16'], 100 * work / loop['seconds'] / 1124100000000000, rel_tol=1e-12)
            and loop['board_energy']['seconds'] == loop['seconds'], 'Weighted actual useful FLOPs and energy over identical common interval')
    worker.write(active / 'all-rank-combined-closure.json', dict(passed=True, actual_productive_updates=n,
        counts=c, raw_issue_ledger_matches=True, finite_Adam_terminal_held=True,
        qualification={key: False for key in ('numerical', 'pilot', 'broader_quality', 'controlled_gain', 'sustained_MFU', 'hardware_limit', 'time_to_equivalent_quality')}))


def controller_source(plan):
    source = prior.controller_source()
    return worker.seams.change(source, (
        (worker.CB + 'worker-v1.py', PREFIX + 'worker-v1.py'),
        ('job[\'timeout_seconds\']==300', "job['timeout_seconds']==plan['budget']['queue_seconds']"),
        ('time.monotonic()-start<=270 and time.monotonic()-began<=285', "time.monotonic()-start<=plan['budget']['child_seconds'] and time.monotonic()-began<=plan['budget']['controller_seconds']"),
        ('["regions_restored"] == 360', '["regions_restored"] == 180 * actual_updates_passes'),
        ('["manual_mm_ledger"]["BF16_input_mm"] == 64320', '["manual_mm_ledger"]["BF16_input_mm"] == 32160 * actual_updates_passes'),
        ('            require(all(row["completed_update1_export"]', '            actual_updates_passes = scope_rows[0]["training_updates_expected"] + 1\n            require(all(row["completed_update1_export"]'),
        ('        verify_combined(active)', '        verify_combined(active, plan)'),
        ('P2P_FUSED_PACK_COMBINED_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD', 'P2P_FUSED_PACK_COMBINED_CONTINUOUS_COMPLETED_ALL_QUALIFICATION_HELD'),
        ("'original_first_productive_update':True,'productive_Adam_updates':1", "'original_first_productive_update':False,'productive_Adam_updates':actual_updates_passes - 1")))


def run(output, plan_path):
    plan = worker.admission(plan_path)
    scope = {**vars(prior.gf.prior.prior.prior.prior.prior.prior.grouped.original),
        '__file__': str(Path(__file__).resolve()), 'PREP': worker.PREP, 'AP': worker.AP,
        'admission': worker.admission, 'verify_combined': verify_combined}
    exec(compile(controller_source(plan), __file__ + ':checked_continuous_controller', 'exec'), scope)
    scope['controller'](output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        worker.require(args.plan in worker.APS.values() and args.output, 'Exact new admitted controller')
        plan = worker.admission(args.plan)
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole bounded continuous controller')))
        signal.alarm(plan['budget']['controller_seconds'])
        try: run(args.output, args.plan)
        finally: signal.alarm(0)
