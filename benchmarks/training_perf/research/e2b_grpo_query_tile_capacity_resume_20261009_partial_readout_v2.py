"""Root-admitted CPU audit of retained outputs from the specific late-source C1."""
import argparse
import math
import os
from pathlib import Path
import resource
import signal
import time

from e2b_grpo_query_tile_capacity_resume_20261009_v1 import (
    HERE, ROOT, POLICY, RESOURCE, UUID, protected as GPU_protected, read, require, sha, write,
)

MISSING = HERE / 'sft31_sdpa_fp64_reference_v1.py'
FAILURE = 'ValueError: Unpinned loaded project source: ' + str(MISSING)


def protected(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
            and set(plan) - set(prep) == {'root_source_admission'}, 'Exact root CPU admission required before retained payloads')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Prepared partial-readout field changed: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and plan['source_sha256'] ==
            {**prep['source_sha256'], review['path']: review['sha256']}, 'Exact prepared CPU closure plus root review required')
    require(plan['numerical_policy'] == POLICY and plan['resource'] == dict(CPU=1, math=1, RAM_GiB=2, worker_seconds=100, queue_seconds=110),
            'Frozen policy and CPU budget required')


def run(plan_path, output):
    started = time.monotonic()
    plan = read(plan_path)
    protected(read(plan['preparation']), plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1 and not output.exists(),
            'Empty CUDA, one CPU and fresh output required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Partial query128 reader100s')))
    signal.setitimer(signal.ITIMER_REAL, 100)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned CPU source/metadata changed: ' + path)
    binding = plan['GPU_operation']
    job = Path(binding['job'])
    gp, manifest = [read(binding[key]['path']) for key in ('admitted_plan', 'manifest')]
    GPU_protected(read(gp['preparation']), gp)
    require(read(job / 'job.json') == manifest and read(job / 'worker/executed-plan.json') == gp, 'Exact failed GPU execution required')
    receipt, launch, runtime = [read(job / path) for path in ('receipt.json', 'launch.json', 'worker/retained-query128-result.json')]
    require(receipt['exit_code'] == 1 and receipt['reason'] == 'completed' and not receipt['timed_out']
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 110
            and runtime['completed'] is False and runtime['error'] == FAILURE, 'Only the specific retained late-source C1 is admitted')
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'e2b_grpo_query_tile_capacity_resume_20261009_v1.py'),
               '--run', '--plan', binding['admitted_plan']['path'], '--output', '{output}']
    require(job.name == manifest['label'] == receipt['label'] and manifest['command'] == command
            and launch['command'] == receipt['command'] == [value.replace('{output}', str(job / 'worker')) for value in command],
            'Exact original GPU argv required')
    require(sha(job / 'job.json') == launch['job_sha256'] == binding['manifest']['sha256']
            and launch['source_sha256'] == manifest['source_sha256'] ==
            {**gp['source_sha256'], gp['preparation']: sha(gp['preparation']), binding['admitted_plan']['path']: binding['admitted_plan']['sha256']}
            and str(MISSING) not in manifest['source_sha256'], 'Actual pinned closure and known omission required')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Original archived source pin changed')
    require(manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0] and launch['uuids'] == [UUID]
            and launch['environment']['CUDA_VISIBLE_DEVICES'] == UUID and len(launch['cores']) == 1
            and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 8
            and manifest['max_gpu_memory_mib'] == {'0': 4096} and manifest['timeout_seconds'] == 110,
            'Actual GPU0 bounded allocation differs')
    require(runtime['numerical_policy'] == POLICY and runtime['resource'] == RESOURCE
            and runtime['precision_flags_restored'] and runtime['active_calls_restored']
            and runtime['timings'] == [] and runtime['timing_dispatched'] is False
            and runtime['one_head_numerical_screen_pass'] is False
            and runtime['new_FP64_GEMMs'] == runtime['model_loads'] == runtime['learner_updates'] == 0,
            'Strict failure, numerical-first timing stop and restored scope required')
    require(runtime['owned_modules_before_arithmetic'] and all(gp['source_sha256'].get(row['path']) == row['sha256']
            for row in runtime['owned_modules_before_arithmetic'].values()), 'Known original loaded project source pins differ')
    require(len(runtime['retained_arrays']) == 8 and set(runtime['metrics']) == {'current_native', 'candidate'}, 'Eight retained outputs and both metric families required')
    import numpy as np
    from e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1 import full_metric
    from sft31_attention_tail_audit_v1 import values
    from sft31_sdpa_fp64_reference_v1 import rounding
    metrics, pairs, outliers = {}, {}, {}
    for name, reference in gp['full_references'].items():
        require(Path(reference['path']).stat().st_size == reference['bytes'] and sha(reference['path']) == reference['sha256'],
                'Existing matching reference changed')
        ref = np.load(reference['path'], mmap_mode='r', allow_pickle=False)
        require(ref.dtype == np.float64 and ref.shape == (7437, 512), 'Full retained reference shape/dtype required')
        arrays = {}
        for arm in ('current_native', 'candidate'):
            link = next(row for row in runtime['retained_arrays'] if row['role'] == arm + '.' + name)
            require(link['path'] == str(job / 'worker' / (arm + '-' + name + '-BF16.npy'))
                    and Path(link['path']).stat().st_size == link['bytes'] and sha(link['path']) == link['sha256'], 'Retained output changed')
            arrays[arm] = np.load(link['path'], mmap_mode='r', allow_pickle=False)
            require(arrays[arm].dtype == np.uint16 and arrays[arm].shape == ref.shape, 'Exact BF16 output layout required')
            metric = full_metric(ref, arrays[arm])
            require(metric == runtime['metrics'][arm][name], 'Independent original-policy metrics differ')
            metrics.setdefault(arm, {})[name] = metric
            # Classification is explanatory only and never changes the frozen numerical verdict.
            rows = []
            for point in metric['first32_strict_outliers']:
                row, feature = point['flat_row'], point['feature']
                ideal = float(ref[row, feature])
                floor, floorbits, spacing = rounding(np.array([ideal]))
                native, candidate = [float(values(np.array([arrays[key][row, feature]], dtype=np.uint16))[0])
                                     for key in ('current_native', 'candidate')]
                row_rms = float(np.sqrt(np.mean(np.asarray(ref[row])**2)))
                rms = metric['reference_RMS']
                budget = POLICY['BF16_ULP_multiplier'] * float(spacing[0]) + POLICY['global_RMS_allowance'] * rms
                rows.append(dict(row=row, feature=feature, reference=ideal, native=native, candidate=candidate,
                                 nearest_BF16=float(floor[0]), nearest_BF16_bits=int(floorbits[0]),
                                 native_BF16_bits=int(arrays['current_native'][row, feature]), candidate_BF16_bits=int(arrays['candidate'][row, feature]),
                                 row_RMS=row_rms, full_reference_RMS=rms,
                                 reference_abs_over_row_RMS=abs(ideal) / row_rms if row_rms else None,
                                 small_output_proxy_abs_below_1percent_row_RMS=bool(row_rms and abs(ideal) < .01 * row_rms),
                                 ULP_allowance=POLICY['BF16_ULP_multiplier'] * float(spacing[0]),
                                 global_RMS_allowance=POLICY['global_RMS_allowance'] * rms,
                                 budget=budget, native_error=abs(native - ideal), candidate_error=abs(candidate - ideal),
                                 native_budget_ratio=abs(native - ideal) / budget if budget else None,
                                 candidate_budget_ratio=abs(candidate - ideal) / budget if budget else None,
                                 native_candidate_absolute_difference=abs(native - candidate),
                                 cancellation_in_underlying_dot_products='unknown; output/reference arrays alone do not identify absolute-sum conditioning'))
            outliers.setdefault(arm, {})[name] = rows
        mismatch = 0
        squared = 0.
        maximum = 0.
        row_ratios = []
        top = []
        for begin in range(0, 7437, 64):
            a, b = [values(np.asarray(arrays[arm][begin:begin + 64])) for arm in ('current_native', 'candidate')]
            difference = np.abs(a - b)
            mismatch += int(np.count_nonzero(arrays['current_native'][begin:begin + 64] != arrays['candidate'][begin:begin + 64]))
            squared += float(np.sum(difference * difference))
            maximum = max(maximum, float(difference.max()))
            ref_rows = np.asarray(ref[begin:begin + 64])
            denominator = np.sqrt(np.mean(ref_rows * ref_rows, axis=1))
            numerator = np.sqrt(np.mean(difference * difference, axis=1))
            require(not np.any((denominator == 0) & (numerator != 0)), 'Pair differs on an exact-zero reference row')
            row_ratios.extend(np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0).tolist())
            count = min(8, difference.size)
            for flat in np.argpartition(difference.ravel(), -count)[-count:]:
                row, feature = np.unravel_index(flat, difference.shape)
                top.append(dict(row=begin + int(row), feature=int(feature), native=float(a[row, feature]), candidate=float(b[row, feature]),
                                reference=float(ref_rows[row, feature]), absolute_difference=float(difference[row, feature])))
            top = sorted(top, key=lambda value: value['absolute_difference'], reverse=True)[:8]
        denominator = float(np.sum(ref * ref))
        pairs[name] = dict(BF16_bit_mismatches_diagnostic=mismatch, elements=ref.size,
                           relative_L2_difference_over_same_ideal_reference=math.sqrt(squared / denominator) if denominator else None,
                           maximum_absolute_difference=maximum,
                           row_difference_over_reference_RMS_percentiles=dict(zip(('p50', 'p95', 'p99', 'max'), np.quantile(row_ratios, (.5, .95, .99, 1)).tolist())),
                           largest8_pair_differences=top, qualification=False)
    strict = {arm: sum(value['coordinate_failures'] for value in entries.values()) for arm, entries in metrics.items()}
    require(strict['current_native'] > 0 and strict['candidate'] > 0, 'This partial C1 retains both original strict failures')
    memory = runtime['memory']
    delta = memory['candidate']['persistent_inputs_bytes'] - memory['current_native']['persistent_inputs_bytes']
    result = dict(status='SPECIFIC_C1_RETAINED_ONE_HEAD_STRICT_FAILURES_INDEPENDENTLY_REPRODUCED',
                  original_GPU_receipt_exit_code=1, original_GPU_error=FAILURE,
                  numerical_policy=POLICY, metrics=metrics, strict_coordinate_failure_totals=strict,
                  outlier_analysis=outliers, native_vs_candidate_diagnostics=pairs,
                  original_timing_dispatched=False, performance_speedup=None,
                  original_memory=memory, memory_scope=dict(persistent_delta_bytes=delta, exactly64MiB=delta == 64 * 2**20,
                                                           common_persistent_baseline=False, workspace_attribution='unknown',
                                                           retained_tensor_leak_attribution='unknown', qualified_memory_gain=None,
                                                           scope='Retained validation-hook observations from the failed worker; original full dense mask remains resident.'),
                  source_scope=dict(original_archived_source_pin_count=len(manifest['source_sha256']), archived_pins_verified=True,
                                    missing_late_metric_helper=str(MISSING), current_CPU_helper_sha256=sha(MISSING),
                                    original_GPU_missing_helper_sha256=None, original_complete_import_source_qualification=False,
                                    final_runtime_UUID_lease_fields_missing=True),
                  scope=gp['represented_scope'], one_head_numerical_qualification=False,
                  all_head_shared_KV_qualification=False, long_context_capacity_qualification=False,
                  GRPO_complete_cycle_qualification=False, GRPO_speedup=None, quality_qualification=False, automatic_promotion=False,
                  GPU_framework_calls=0, new_FP64_GEMMs=0, model_loads=0, learner_updates=0,
                  GPU_operation=binding, reader_sha256=sha(__file__), CPU_plan_sha256=sha(plan_path),
                  seconds=time.monotonic() - started, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    output.mkdir()
    write(output / 'retained-query128-partial-independent-result-v2.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed": false, "GPU_framework_calls": 0}')
        return
    require(args.plan and args.output, 'Exact root CPU plan and fresh output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
