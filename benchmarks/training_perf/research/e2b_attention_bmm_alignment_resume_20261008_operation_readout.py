"""Actual operation receipt/metric audit and selected-coordinate cancellation evidence."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_operation as original

HERE, ROOT = original.HERE, original.ROOT
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_head0_operation_resume_20261008_gpu1_v1'


def payload(path, key):
    import numpy as np
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        header = json.loads(stream.read(size))
    entry = header[key]
    original.require(entry['dtype'] == 'BF16', 'Actual represented BF16 operand')
    return np.memmap(path, mode='r', dtype='<u2', shape=tuple(entry['shape']),
                     offset=8 + size + entry['data_offsets'][0])


def assess(output):
    began = time.monotonic()
    read, sha, require = original.read, original.sha, original.require
    require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU44 and empty CUDA')
    plan_path = HERE / 'e2b-attention-bmm-alignment-resume-20261008-operation-admitted-plan-v1.json'
    manifest_path = HERE / 'e2b-attention-bmm-alignment-resume-20261008-operation-manifest-v1.json'
    plan, manifest = read(plan_path), read(manifest_path)
    original.plan_contract(read(original.PREP), plan)
    require(read(JOB / 'job.json') == manifest and read(JOB / 'worker/executed-plan.json') == plan, 'Actual source-bound queue/execution')
    receipt, launch, runtime = [read(JOB / name) for name in ('receipt.json', 'launch.json', 'worker/operation-result.json')]
    require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150, 'Closed successful operation receipt')
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(original.__file__)), '--run', '--plan', str(plan_path), '--output', str(JOB / 'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['gpus'] == receipt['gpus'] == launch['gpus'] == [1]
            and launch['uuids'] == [original.UUID] and launch['environment']['CUDA_VISIBLE_DEVICES'] == original.UUID,
            'Actual command and G1 identity')
    require(launch['job_sha256'] == sha(manifest_path) and launch['source_sha256'] == manifest['source_sha256']
            and manifest['source_sha256'] == {**plan['source_sha256'], str(plan_path): sha(plan_path)}, 'Exact declared source closure')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(JOB / 'sources' / digest) == digest, 'Archived declared source changed')
    require(runtime['completed'] is True and runtime['error'] is None and runtime['worker_sha256'] == sha(original.__file__)
            and runtime['plan_sha256'] == sha(plan_path) and runtime['UUID'] == original.UUID
            and runtime['capability'] == [12, 0] and runtime['CPU_affinity'] == launch['cores']
            and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
            and runtime['Torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
            and runtime['worker_seconds'] <= 120 and runtime['peak_reserved_bytes'] <= 11 * 2**30
            and runtime['peak_RSS_bytes'] <= 16 * 2**30 and runtime['precision_flags_restored'] is True,
            'Actual worker identity, restoration and bounded resources')
    require(len(set(runtime['inherited_leases'])) == 2 and all(n >= 3 for n in runtime['inherited_leases'])
            and all(runtime[k] is False for k in ('actual_uncaptured_heads_repeated', 'controlled_timing',
                'complete_attention_VJP_or_SFT_accuracy', 'quality_qualified', 'automatic_promotion')), 'Original lease/scope flags')
    cases = original.capture_cases(plan)
    require([r['name'] for r in runtime['cases']] == list(original.NAMES), 'All six actual contractions covered')
    summaries, cancellation = [], []
    for stage, case in zip(runtime['cases'], cases):
        require(stage['original_capture'] == case['proof'] and stage['actual_head'] == 0
                and stage['original_A_metadata'] == case['tensors']['A'] and stage['original_B_metadata'] == case['tensors']['B'],
                'Actual represented source operands and strides')
        for arm, timing in stage['timing'].items():
            require(len(timing['samples_ms']) == 3 and all(math.isfinite(x) and x > 0 for x in timing['samples_ms'])
                    and timing['median_ms'] == sorted(timing['samples_ms'])[1]
                    and timing['includes_materialization_and_crop'] is True, 'Complete original timing sample screen')
        for arm, metric in stage['numerical'].items():
            require(metric['elements'] == math.prod(case['tensors']['Y']['represented_shape'])
                    and sum(metric['error_over_budget_histogram']['counts']) == metric['elements']
                    and len(metric['first32_strict_outliers']) <= 32 and len(metric['largest16_absolute_errors']) <= 16
                    and metric['coordinate_and_each_row_gates_pass'] ==
                    (metric['coordinate_failures'] == metric['each_row_failures'] == metric['nonzero_error_on_exact_zero_rows'] == 0),
                    'Source-bound full-array metric/gate consistency')
        for arm in ('native_bmm_onehead', 'padding8_mm'):
            screen = stage['screen'][arm]
            ratio = stage['timing'][arm]['median_ms'] / stage['timing']['native_mm']['median_ms']
            require(ratio == screen['ratio_to_native_mm'], 'Exact recorded relative timing')
            if ratio > 1.10:
                require(screen['status'] == 'STOPPED_CLEARLY_SLOWER' and arm not in stage['numerical'], 'Slow candidate stopped before numerical evaluation')
            else:
                require(screen['numerical_gate'] == stage['numerical'][arm]['coordinate_and_each_row_gates_pass'], 'Original strict numerical gate')
        summaries.append(dict(name=stage['name'], timing_ms={arm: t['median_ms'] for arm, t in stage['timing'].items()},
            numerical={arm: {key: m[key] for key in ('coordinate_failures', 'each_row_failures',
                'nonzero_error_on_exact_zero_rows', 'max_budget_ratio', 'relative_L2', 'direct_BF16_floor_relative_L2')}
                for arm, m in stage['numerical'].items()}, screen=stage['screen']))
        if stage['name'] not in ('forward-AV', 'backward-QK-0', 'backward-QK-1'):
            continue
        import numpy as np
        from sft31_attention_tail_audit_v1 import values
        a, b = [payload(Path(case['proof']['path']), key) for key in ('A', 'B')]
        for arm in ('native_mm', 'padding8_mm'):
            for outlier in stage['numerical'].get(arm, {}).get('first32_strict_outliers', [])[:6]:
                row, col = outlier['flat_row'], outlier['feature']
                products = values(a[row]) * values(b[:, col])
                exact_sum, abs_sum = math.fsum(products.tolist()), math.fsum(np.abs(products).tolist())
                reference = outlier['reference64']
                spacing = math.ldexp(1., max(math.frexp(abs(reference))[1] - 8, -133))
                floor = math.copysign(round(abs(reference) / spacing) * spacing, reference)
                cancellation.append(dict(case=stage['name'], arm=arm, row=row, col=col,
                    represented_BF16_products_CPU_fsum=exact_sum, reported_F64=reference,
                    CPU_reference_absolute_difference=abs(exact_sum - reference), sum_absolute_products=abs_sum,
                    cancellation_condition=abs_sum / abs(exact_sum) if exact_sum else None,
                    direct_BF16_rounding_error=abs(floor - reference), reported_absolute_error=outlier['absolute_error'],
                    unchanged_coordinate_budget=outlier['coordinate_budget'],
                    rounding_floor_within_budget=abs(floor - reference) <= outlier['coordinate_budget']))
        del a, b
    gaps = [str(HERE / name) for name in ('e2b_owner_snapshot_v2.py', 'sft31_sdpa_fp64_reference_v1.py')
            if str(HERE / name) not in manifest['source_sha256']]
    capture_manifest = read(HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-manifest-v2.json')
    capture_gaps = [str(HERE / 'e2b_owner_snapshot_v2.py')] if str(HERE / 'e2b_owner_snapshot_v2.py') not in capture_manifest['source_sha256'] else []
    hwm = int(next(row.split()[1] for row in Path('/proc/self/status').read_text().splitlines() if row.startswith('VmHWM:'))) * 1024
    require(hwm <= 700 * 2**20 and time.monotonic() - began <= 120, 'Bounded CPU audit and cancellation diagnosis')
    result = dict(schema='e2b_attention_bmm_alignment_actual_operation_readout_v1',
        status='RETAINED_OPERATION_DIAGNOSTIC_SOURCE_GAPS_AND_STRICT_FAILURES', actual_receipt_and_declared_archive_pass=True,
        owned_source_closure_complete=not gaps, unarchived_direct_local_dependencies=gaps,
        original_capture_owner_helper_source_gap=capture_gaps, frozen_capture_result_unchanged=True,
        GPU_receipt=receipt, operation_result_sha256=sha(JOB / 'worker/operation-result.json'),
        source_bound_reported_full_array_metrics=True, independent_full_array_recompute=False,
        numerical_qualification=False, controlled_performance=False, SFT_promotion=False, automatic_promotion=False,
        cases=summaries, selected_coordinate_CPU_cancellation=cancellation,
        precision_evidence='Frozen executed worker sets four precision flags false in its try scope and restores in finally; restored scalar is true.',
        CPU_affinity=[44], peak_RSS_bytes=hwm, wall_seconds=time.monotonic() - began)
    original.write(output, result)
    print(json.dumps({key: result[key] for key in ('status', 'owned_source_closure_complete', 'peak_RSS_bytes', 'wall_seconds')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    assess(parser.parse_args().output)
