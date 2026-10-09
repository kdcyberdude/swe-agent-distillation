"""Bounded independent retained one-head query128 assessment; no GPU or new reference."""
import argparse
import os
from pathlib import Path
import resource
import signal
import time

from e2b_grpo_query_tile_capacity_resume_20261009_v1 import (
    HERE, ROOT, POLICY, RESOURCE, UUID, protected, read, require, sha, write,
)


def run(job, plan_path, manifest_path, output):
    started = time.monotonic()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1
            and not output.exists(), 'One CPU, empty CUDA and fresh output required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Independent query128 reader110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    plan, manifest = read(plan_path), read(manifest_path)
    protected(read(plan['preparation']), plan)
    require(manifest == read(job / 'job.json'), 'Exact completed manifest required')
    receipt, launch, runtime = [read(job / path) for path in ('receipt.json', 'launch.json', 'worker/retained-query128-result.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= RESOURCE['queue_seconds']
            and job.name == receipt['label'] == manifest['label'], 'Successful exact worker closure required')
    expected = [str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'e2b_grpo_query_tile_capacity_resume_20261009_v1.py'),
                '--run', '--plan', str(plan_path), '--output', '{output}']
    require(manifest['command'] == expected and launch['command'] == receipt['command'] ==
            [value.replace('{output}', str(job / 'worker')) for value in expected], 'Exact original argv required')
    require(sha(job / 'job.json') == launch['job_sha256'] == sha(manifest_path)
            and launch['source_sha256'] == manifest['source_sha256'] ==
            {**plan['source_sha256'], plan['preparation']: sha(plan['preparation']), str(plan_path): sha(plan_path)}
            and read(job / 'worker/executed-plan.json') == plan, 'Exact actual source/plan closure required')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived source changed')
    require(manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0]
            and launch['uuids'] == [UUID] and launch['environment']['CUDA_VISIBLE_DEVICES'] == UUID
            and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and len(launch['cores']) == 1
            and manifest['max_ram_gib'] == 8 and manifest['max_gpu_memory_mib'] == {'0': 4096}
            and manifest['timeout_seconds'] == 110 and manifest['kind'] == 'diagnostic'
            and manifest['diagnostic_timing'] is True, 'Actual one-GPU0 bounded diagnostic allocation differs')
    require(runtime['completed'] and runtime['error'] is None and runtime['plan_sha256'] == sha(plan_path)
            and runtime['worker_sha256'] == plan['worker_sha256'] and runtime['numerical_policy'] == POLICY
            and runtime['resource'] == RESOURCE and runtime['source_sha256'] == plan['source_sha256']
            and runtime['UUID'] == UUID and runtime['physical_GPU'] == 0 and runtime['capability'] == [12, 0]
            and runtime['CPU_affinity'] == launch['cores'] and runtime['Torch_git'] == plan['Torch_git']
            and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
            and runtime['precision_flags_all_false'] and runtime['precision_flags_restored'] and runtime['active_calls_restored']
            and 0 < runtime['worker_seconds'] <= 90 and runtime['peak_RSS_bytes'] <= 8 * 2**30
            and runtime['final_GPU_MiB'] - runtime['baseline_GPU_MiB'] <= 4096,
            'Actual resource/precision/runtime evidence differs')
    require(len(runtime['inherited_leases']) == len(set(runtime['inherited_leases'])) == 2
            and all(type(value) is int and value >= 3 for value in runtime['inherited_leases']), 'Inherited global/UUID lease evidence required')
    for inventory in (runtime['owned_modules_before_arithmetic'], runtime['owned_modules_at_exit']):
        require(inventory and all(plan['source_sha256'].get(row['path']) == row['sha256'] for row in inventory.values()),
                'Loaded project import/source bindings required')
    require(all(runtime['owned_modules_at_exit'].get(name) == value
                for name, value in runtime['owned_modules_before_arithmetic'].items()), 'Actual loaded project source changed')
    for key in ('GRPO_fixture', 'all_head_shared_KV_qualified', 'long_context_capacity_qualified',
                'training_quality_qualified', 'broader_quality_qualified', 'controlled_whole_job_performance', 'automatic_promotion'):
        require(runtime[key] is False, 'Operation scope changed: ' + key)
    require(runtime['new_FP64_GEMMs'] == runtime['model_loads'] == runtime['learner_updates'] == 0,
            'Zero new references/models/learner updates required')
    require(not any(row['shape'] == [1, 1, 7437, 7437] and not row['actual_mask_storage']
                    for row in runtime['saved_tensor_ledger']['candidate']),
            'Candidate must not retain full quadratic scores/probabilities')
    for arm, calls in runtime['call_ledgers'].items():
        require(len(calls) == 1 and calls[0]['Q_shape'] == calls[0]['K_shape'] == calls[0]['V_shape'] == [1, 1, 7437, 512]
                and calls[0]['GQA_groups'] == 1 and calls[0]['mask_shape'] == [1, 1, 7437, 7437]
                and calls[0]['mask_dtype'] == 'torch.bfloat16' and calls[0]['scale'] == 1.
                and calls[0]['dropout'] == 0. and calls[0]['sliding_window'] is None,
                'One true retained head/full-mask numerical call required')
        if arm == 'candidate':
            require(calls[0]['query_tile'] == 128 and calls[0]['planned_query_tiles'] == 59
                    and calls[0]['F32_shared_casts_outside_tiles'] and calls[0]['nested_nonreentrant_tile_checkpoint']
                    and calls[0]['probability_exported'] is False, 'Actual query128 recompute witness differs')
    import numpy as np
    from e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1 import full_metric
    metrics = {}
    for arm in ('current_native', 'candidate'):
        metrics[arm] = {}
        for name, reference in plan['full_references'].items():
            require(sha(reference['path']) == reference['sha256'], 'Matching retained reference changed')
            link = next(row for row in runtime['retained_arrays'] if row['role'] == arm + '.' + name)
            require(link['path'] == str(job / 'worker' / (arm + '-' + name + '-BF16.npy'))
                    and Path(link['path']).stat().st_size == link['bytes'] and sha(link['path']) == link['sha256'], 'Retained output changed')
            ref, bits = [np.load(path, mmap_mode='r', allow_pickle=False) for path in (reference['path'], link['path'])]
            require(ref.dtype == np.float64 and bits.dtype == np.uint16 and ref.shape == bits.shape == (7437, 512), 'Exact reference/output layout required')
            metrics[arm][name] = full_metric(ref, bits)
            require(metrics[arm][name] == runtime['metrics'][arm][name], 'Independently reproduced metrics differ')
    passed = all(value['coordinate_and_each_row_gates_pass'] for values in metrics.values() for value in values.values())
    require(passed == runtime['one_head_numerical_screen_pass'] == runtime['timing_dispatched'], 'Frozen before-timing numerical decision differs')
    require(len(runtime['timings']) == (6 if passed else 0), 'Bounded numerical-first timing count differs')
    summary = {}
    for arm in ('current_native', 'candidate'):
        measured = runtime['memory'][arm]
        require(measured['peak_reserved_bytes'] <= 3.5 * 2**30 and measured['incremental_peak_bytes'] ==
                measured['peak_allocated_bytes'] - measured['persistent_inputs_bytes'], 'Measured memory scope differs')
        samples = [row['wall_seconds'] for row in runtime['timings'] if row['arm'] == arm]
        summary[arm] = dict(memory=measured, samples_seconds=samples, median_seconds=sorted(samples)[1] if samples else None)
    result = dict(status='RETAINED_ONE_HEAD_REFERENCE_PASS' if passed else 'RETAINED_ONE_HEAD_STRICT_FAILURE_RETAINED',
                  one_head_numerical_screen_pass=passed, numerical_policy=POLICY, metrics=metrics, measurements=summary,
                  operation_speed_ratio=summary['current_native']['median_seconds'] / summary['candidate']['median_seconds'] if passed else None,
                  GPU_framework_calls=0, new_FP64_GEMMs=0, model_loads=0, learner_updates=0,
                  GRPO_complete_cycle_qualified=False, GRPO_speedup=None, all_head_shared_KV_qualified=False,
                  long_context_capacity_qualified=False, quality_qualified=False, automatic_promotion=False,
                  plan=dict(path=str(plan_path), sha256=sha(plan_path)), manifest=dict(path=str(manifest_path), sha256=sha(manifest_path)),
                  source_reader_sha256=sha(__file__), input_scope=plan['represented_scope'],
                  seconds=time.monotonic() - started, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    output.mkdir()
    write(output / 'retained-query128-independent-result.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--job', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed": false, "GPU_framework_calls": 0}')
        return
    require(args.job and args.plan and args.manifest and args.output, 'Exact completed job/plan/manifest/fresh output required')
    run(args.job, args.plan, args.manifest, args.output)


if __name__ == '__main__':
    main()
