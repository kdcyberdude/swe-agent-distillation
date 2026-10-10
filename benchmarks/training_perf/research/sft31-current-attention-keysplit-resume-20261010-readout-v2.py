"""Default-off metadata/source closure; no trace, reference or tensor values."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention-keysplit-resume-20261010-'
QUALIFICATION = {key: False for key in ('numerical', 'pilot', 'performance',
    'broader_quality', 'time_to_equivalent_quality', 'sustained', 'hardware_limit')}


def require(value, message):
    if not value:
        raise ValueError(message)


class Budget:
    def __init__(self):
        self.bytes = 0
        self.cache = {}

    def record(self, path):
        path = Path(path)
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        require(not str(path).endswith(('.safetensors', '-trace.json', '.trace.json')),
                'No reference/tensor/raw-trace reads')
        if path in self.cache:
            old, body, ref = self.cache[path]
            require(identity == old, 'Unchanged cached metadata/source')
            return ref, body
        require(0 < stat.st_size <= 4 * 2**20 and self.bytes + stat.st_size <= 32 * 2**20,
                'Source/metadata32MiB and per-file4MiB caps')
        body = path.read_bytes()
        after = path.stat()
        require(identity == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                and len(body) == stat.st_size, 'Stable source/metadata read')
        self.bytes += len(body)
        ref = dict(path=str(path), bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        self.cache[path] = (identity, body, ref)
        return ref, body

    def json(self, path, expected=None):
        ref, body = self.record(path)
        if expected is not None:
            require(ref == expected, 'Exact evidence path/size/digest')
        return ref, json.loads(body)


def check_variant(variant, card):
    split, scope = variant['requested_num_splits_key'], variant['strict_scope']
    require(split in (1, 2, 4, 8) and variant['head_chunk'] == 32
            and variant['original_forward_code_unchanged'] is True
            and variant['private_backward_namespaces_only'] is True,
            'Actual common outer forward/private backward32')
    require(scope['completed'] is True and scope['rank'] == card
            and scope['mode'] == ('control' if split == 1 else 'candidate')
            and scope['class_backward_restored'] is True and scope['flags_final'] == [False] * 5
            and scope['CUBLAS_WORKSPACE_CONFIG'] is None and scope['CUBLAS_environment_unchanged'] is True
            and scope['strict_region_counts'] == {'warmup': 2, 'productive': 2}
            and scope['regions_restored_before_accumulation'] == 4
            and scope['complete_backward_calls'] == scope['False5_complete_backward_returns'] == 2
            and scope['secondary_errors'] == [], 'Actual strict/helper restoration/counts')
    inverse = scope['source_inverse']
    require(inverse['accumulator_device'] == 'gpu'
            and inverse['complete_accumulators_staged_to_CPU_before_original_final_casts'] is False,
            'Current GPU accumulator/return stage')
    ledger = variant['keysplit_ledger']
    require(ledger['requested_key_splits'] == split, 'Actual requested split ledger')
    if split == 1:
        require(ledger['native_strict_control'] is True, 'Native strict control ledger')
    else:
        require(all(ledger.get(key) == 4 for key in ('common_forward_calls', 'backward_calls',
                'deterministic_flags_restored')) and ledger['secondary_errors'] == []
                and ledger['stock_reduction_order_qualified'] is False,
                'Custom split forward/backward/restore4, stock ordering unqualified')
    require(set(variant['metrics']) == {'Y', 'gQ', 'gK', 'gV'}, 'Four actual outputs')
    decisions = {}
    for name, item in variant['metrics'].items():
        require(len(item['SHA256']) == 64, 'Actual represented-output hash diagnostic')
        decisions[name] = {}
        for policy in ('repeat', 'retained_FP32_reference', 'strict_split1_pair_diagnostic'):
            metric = item[policy]
            require(metric['finite'] is True and isinstance(metric['passed'], bool)
                    and math.isfinite(metric['relative_L2']) and metric['relative_L2'] >= 0
                    and math.isfinite(metric['max_abs']) and metric['max_abs'] >= 0
                    and all(isinstance(metric[key], int) and metric[key] >= 0 for key in
                        ('coordinate_failures', 'row_failures', 'exact_zero_rows', 'exact_zero_row_failures'))
                    and len(metric['first32_coordinate_outliers']) <= 32,
                    'Actual finite/error-distribution schema; failed policies remain diagnostics')
            decisions[name][policy] = metric['passed']
    require(all(math.isfinite(variant[key]) and variant[key] >= 0 for key in
                ('unprofiled_host_seconds_diagnostic', 'profiled_host_seconds_diagnostic', 'board_energy_joules')),
            'Actual diagnostic timing and board energy')
    require(variant['profile']['GPU_kernel_events'] > 0, 'Actual compact CUDA profile summary')
    return decisions


def close(bound, budget):
    require(bound['root_cost_admitted'] is True and bound['reader_source'] ==
            budget.record(Path(__file__).resolve())[0], 'Actual root reader/cost pin')
    card = bound['GPU']
    require(card in (3, 0), 'Prepared physical card')
    prep_path = HERE / (PREFIX + f'preparation-gpu{card}-v2.json')
    ap_path = HERE / (PREFIX + f'admitted-plan-gpu{card}-v2.json')
    _, prep = budget.json(prep_path)
    _, plan = budget.json(ap_path, bound['AP'])
    _, manifest = budget.json(bound['MF']['path'], bound['MF'])
    admission_ref, admitted = budget.json(bound['actual_root_admission']['path'], bound['actual_root_admission'])
    require(admitted['passed'] is True and any(row['card'] == card
            and row['admission_passed'] is True and row['AP'] == bound['AP']
            and row['MF'] == bound['MF'] for row in admitted['admissions']),
            'Actual root admission joins this AP/MF/card')
    require(prep['default_off'] and not prep['dispatch_allowed'] and not plan['default_off']
            and plan['dispatch_allowed'] and set(plan) == set(prep) | {'root_source_admission'}
            and all(plan[key] == value for key, value in prep.items()
                if key not in ('default_off', 'dispatch_allowed')), 'Protected actual AP')
    review_ref, review = budget.json(plan['root_source_admission']['path'])
    require(review_ref['sha256'] == plan['root_source_admission']['sha256']
            and review['source_review_passed'] is True, 'Root source/cost admission')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / prep['job_label']
    output = job / 'worker'
    receipt_ref, receipt = budget.json(job / 'receipt.json')
    launch_ref, launch = budget.json(job / 'launch.json')
    sources = {**prep['source_sha256'], str(prep_path): budget.record(prep_path)[0]['sha256'],
               str(ap_path): bound['AP']['sha256']}
    command = [str(output) if value == '{output}' else value for value in prep['root_command']]
    require(manifest['source_sha256'] == launch['source_sha256'] == sources
            and launch['job_sha256'] == bound['MF']['sha256']
            and receipt['label'] == manifest['label'] == prep['job_label']
            and receipt['command'] == launch['command'] == command
            and [str(output) if value == '{output}' else value for value in manifest['command']] == command
            and manifest['decision'] == prep['decision'], 'Actual AP/MF/job/source/argv lineage')
    require(receipt['gpus'] == launch['gpus'] == manifest['gpus'] == [card]
            and manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True
            and manifest['cpu_threads'] == manifest['worker_threads'] == 1
            and manifest['timeout_seconds'] == 75 and manifest['max_ram_gib'] == 4
            and manifest['max_gpu_memory_mib'] == {str(card): 4096}
            and manifest['max_artifact_bytes'] == 64 * 2**20
            and launch['uuids'] == [prep['GPU']['UUID']] and len(launch['cores']) == 1
            and launch['environment']['CUDA_VISIBLE_DEVICES'] == prep['GPU']['UUID']
            and all(launch['environment'][key] == '1' for key in
                ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Executed card/CPU/resource contract; no availability inference')
    source_bytes, archive_bytes = 0, 0
    for path, digest in sources.items():
        current, _ = budget.record(path)
        archive, _ = budget.record(job / 'sources' / digest)
        require(current['sha256'] == archive['sha256'] == digest, 'Current and archived selected source')
        source_bytes += current['bytes']; archive_bytes += archive['bytes']
    scalar_path = output / 'keysplit-screen.json'
    scalar_ref, scalar = budget.json(scalar_path) if scalar_path.exists() else (None, None)
    result = dict(schema='independent_stock_keysplit_actual_readout_v2', refresh_utc=datetime.now(timezone.utc).isoformat(),
        GPU=card, AP=bound['AP'], MF=bound['MF'], root_source_review=review_ref,
        actual_root_admission=admission_ref,
        actual_receipt=receipt_ref, actual_launch=launch_ref, scalar_report=scalar_ref,
        source_archive_passed=True, source_count=len(sources), current_source_bytes=source_bytes,
        archive_source_bytes=archive_bytes, queue_wall_seconds=receipt['wall_seconds'],
        runtime_passed=False, qualification=dict(QUALIFICATION), learner_updates=0,
        actual_reference_tensor_raw_trace_bytes_read=0,
        unknown=['Training/whole-job gain, useful MFU, time to equivalent quality and sustained600s result.',
                 'Achieved occupancy and measured HBM/PCIe byte counters.',
                 'Post-job GPU availability requires fresh ownership/lease evidence.'])
    if receipt['exit_code'] != 0 or receipt['timed_out'] or receipt['reason'] != 'completed':
        result.update(status='ACTUAL_OPERATION_FAILED_NO_QUALIFICATION', exit_code=receipt['exit_code'],
            timed_out=receipt['timed_out'], scalar_failure=scalar, completed_operations_unknown=True)
        return result
    require(scalar is not None and scalar['status'] ==
            'ACTUAL_GLOBAL512_STOCK_KEYSPLIT_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD'
            and scalar['full_operations_completed'] == 8
            and scalar['references_computed'] == scalar['FP64_contractions'] == 0
            and scalar['flags_restored'] is True and scalar['owned_allocator_cleanup_pass'] is True
            and scalar['final_allocator_bytes'] == 0 and 0 < scalar['peak_allocator_bytes'] <= 3 * 2**30
            and 0 < scalar['whole_worker_seconds'] <= 60 and not scalar['secondary_cleanup_errors']
            and not scalar.get('primary_error') and not any(scalar['qualification'].values())
            and len(set(scalar['lease_FDs'])) == 2 and all(isinstance(fd, int) and fd >= 0
                for fd in scalar['lease_FDs']), 'Actual complete8/lease guard/flags/allocator cleanup')
    require(len(scalar['cases']) == 1 and scalar['cases'][0]['kind'] == 'global'
            and [row['requested_num_splits_key'] for row in scalar['cases'][0]['variants']] == [1, 2, 4, 8],
            'Actual global-only four arms; local unscreened')
    decisions = {str(row['requested_num_splits_key']): check_variant(row, card)
                 for row in scalar['cases'][0]['variants']}
    artifact_bytes = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
    require(artifact_bytes <= 64 * 2**20 and scalar_ref['bytes'] <= 2**20, 'Actual artifact caps')
    result.update(status='CLOSED_GLOBAL512_KEYSPLIT_OPERATION_DIAGNOSTIC_ALL_QUALIFICATION_HELD',
        runtime_passed=True, full_operations=8, worker_seconds=scalar['whole_worker_seconds'],
        peak_allocator_bytes=scalar['peak_allocator_bytes'], artifact_bytes=artifact_bytes,
        policy_diagnostics=decisions, cases=scalar['cases'],
        measurement_scope='First use and profiled repeat separately; ordered operation screen, not controlled training speed. '
            'Profiler energy includes overhead/idle. Kernel sums overlap; phase unions stay same-rank. '
            'Stock split reduction changes rounding; original reference uncertainty/absolute failures remain held.')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true'); parser.add_argument('--bound', type=Path)
    parser.add_argument('--result', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"actual_payload_framework_GPU_reads":0}'); return
    require(args.bound and args.result and not args.result.exists(), 'New root-bound output only')
    require(sorted(os.sched_getaffinity(0)) == [46] and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Explicit CPU46/math1/noCUDA allocation')
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20)); signal.alarm(90)
    budget, started = Budget(), time.monotonic()
    result = close(budget.json(args.bound)[1], budget)
    result.update(CPU_read_bytes=budget.bytes, CPU_seconds=time.monotonic() - started)
    body = json.dumps(result, indent=2, allow_nan=False) + '\n'
    require(len(body.encode()) <= 2**20, 'Readout1MiB cap')
    with args.result.open('x') as stream: stream.write(body)
    signal.alarm(0)
    print(json.dumps({key: result[key] for key in ('status', 'runtime_passed', 'CPU_read_bytes', 'CPU_seconds')}))


if __name__ == '__main__':
    main()
