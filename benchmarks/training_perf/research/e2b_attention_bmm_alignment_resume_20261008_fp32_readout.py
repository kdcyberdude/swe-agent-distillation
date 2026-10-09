"""CPU-only typed audit of the frozen actual FP32 v2 head0 operation."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import time

import e2b_attention_bmm_alignment_resume_20261008_fp32_v2 as worker

original = worker.prior.original
HERE, ROOT = original.HERE, original.ROOT
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_head0_FP32_resume_20261008_gpu1_v2'
ARMS = ('FP32_input_mm', 'FP32_splitK4_F64_sum', 'FP32_splitK16_F64_sum')


def assess(output):
    began = time.monotonic()
    read, sha, require = original.read, original.sha, original.require
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU46 and empty CUDA')
    plan_path = HERE / 'e2b-attention-bmm-alignment-resume-20261008-fp32-admitted-plan-v2.json'
    manifest_path = HERE / 'e2b-attention-bmm-alignment-resume-20261008-fp32-manifest-v2.json'
    plan, manifest = read(plan_path), read(manifest_path)
    receipt, launch, runtime = [read(JOB / name) for name in ('receipt.json', 'launch.json', 'worker/operation-result.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150
            and runtime['completed'] is True and runtime['error'] is None, 'Closed successful actual operation')
    prep = read(worker.PREP)
    worker.plan_contract(prep, plan)
    require(plan['policy'] == json.loads(json.dumps(worker.prior.POLICY)), 'Unchanged original arithmetic budgets')
    require(read(JOB / 'job.json') == manifest and read(JOB / 'worker/executed-plan.json') == plan, 'Actual source-bound execution')
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--run', '--plan', str(plan_path), '--output', str(JOB / 'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['command'] == command[:-1] + ['{output}']
            and manifest['gpus'] == receipt['gpus'] == launch['gpus'] == [1] and launch['uuids'] == [original.UUID]
            and launch['environment']['CUDA_VISIBLE_DEVICES'] == original.UUID, 'Exact command and G1 identity')
    require(manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
            and manifest['max_gpu_memory_mib'] == {'1': 12288} and manifest['timeout_seconds'] == 150
            and manifest['environment'] == {} and manifest['kind'] == 'diagnostic'
            and manifest['diagnostic_timing'] is True, 'Original declared resource and timing scope')
    require(launch['job_sha256'] == sha(manifest_path) and launch['source_sha256'] == manifest['source_sha256']
            and manifest['source_sha256'] == {**plan['source_sha256'], str(plan_path): sha(plan_path)}, 'Exact declared source closure')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(JOB / 'sources' / digest) == digest, 'Archived declared source changed')
    for path, digest in manifest['source_sha256'].items():
        require(sha(path) == digest, 'Actual declared source changed')
    inventory = runtime['owned_modules_before_arithmetic']
    require(inventory == runtime['owned_modules_at_exit'] == read(JOB / 'worker/owned-module-inventory-before-arithmetic.json'),
            'Actual before/after import inventory unchanged')
    files = {row['path'] for row in inventory.values()}
    expected = {str(HERE / name) for name in ('e2b_attention_bmm_alignment_resume_20261008_fp32_v2.py',
        'e2b_attention_bmm_alignment_resume_20261008_fp32.py', 'e2b_attention_bmm_alignment_resume_20261008_operation.py',
        'e2b_actor_density_v1.py', 'e2b_owner_snapshot_v2.py', 'e2b_query_tiled_attention_operation_resume_20261008.py',
        'e2b_query_tiled_attention_readout_resume_20261008.py', 'e2b_gelu_product_backward_readout_resume_20261008.py',
        'sft31_sdpa_fp64_reference_v1.py', 'sft31_attention_tail_audit_v1.py')}
    expected.update(str(ROOT / name) for name in ('benchmarks/gpu_setup/run.py', 'benchmarks/training_perf/gpu_queue.py'))
    # The operation and FP32 worker are distinct; aliases __main__/__mp_main__ share one file.
    require(files == expected and len(inventory) == 13 and len(files) == 12, 'Exact actual owned import closure')
    for row in inventory.values():
        require(plan['source_sha256'].get(row['path']) == row['sha256'] == sha(row['path']), 'Actual owned imported module pin')
    require(runtime['schema'] == 'e2b_attention_bmm_alignment_FP32_operation_v1'
            and runtime['worker_sha256'] == sha(worker.__file__) and runtime['plan_sha256'] == sha(plan_path)
            and runtime['UUID'] == original.UUID and runtime['physical_GPU'] == 1 and runtime['capability'] == [12, 0]
            and runtime['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 1
            and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
            and runtime['Torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
            and runtime['worker_seconds'] <= 120 and runtime['peak_reserved_bytes'] <= 11 * 2**30
            and runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] and runtime['peak_RSS_bytes'] <= 16 * 2**30
            and runtime['precision_flags_restored'] is True and runtime['precision_flags_false_during_arithmetic_source_guarded'] is True,
            'Actual identity, precision restoration and bounded resource evidence')
    require(len(set(runtime['inherited_leases'])) == 2 and all(n >= 3 for n in runtime['inherited_leases'])
            and all(runtime[key] is False for key in ('actual_uncaptured_heads_repeated', 'controlled_timing',
                'complete_attention_VJP_or_SFT_accuracy', 'quality_qualified', 'automatic_promotion')), 'Lease and operation-only scope')
    cases = {row['name']: row for row in original.capture_cases(plan)}
    require([row['name'] for row in runtime['cases']] == list(worker.prior.NAMES), 'Exactly the two declared actual cases')
    summaries = []
    for row in runtime['cases']:
        case = cases[row['name']]
        require(row['original_capture'] == case['proof'] and row['actual_head'] == 0
                and row['represented_inputs_and_incoming_from_actual_capture'] is True
                and row['original_A_metadata'] == case['tensors']['A'] and row['original_B_metadata'] == case['tensors']['B']
                and row['native_mm_repeat_BF16_bytes_exact_diagnostic'] is True
                and row['repeat_accuracy_reuses_identical_native_output'] is True, 'Actual BF16 head0 operands, original strides and repeat control')
        require(set(row['timing']) == {'native_mm', *ARMS} and set(row['screen']) == set(ARMS), 'All declared timing arms')
        for timing in row['timing'].values():
            require(len(timing['samples_ms']) == 3 and all(math.isfinite(x) and x > 0 for x in timing['samples_ms'])
                    and timing['median_ms'] == sorted(timing['samples_ms'])[1]
                    and timing['includes_materialization_and_crop'] is True, 'Cast/allocation-inclusive timing screen')
        for metric in row['numerical'].values():
            require(metric['elements'] == math.prod(case['tensors']['Y']['represented_shape'])
                    and sum(metric['error_over_budget_histogram']['counts']) == metric['elements']
                    and len(metric['first32_strict_outliers']) == min(32, metric['coordinate_failures'])
                    and all(o['absolute_error'] > o['coordinate_budget'] for o in metric['first32_strict_outliers'])
                    and metric['coordinate_and_each_row_gates_pass'] ==
                    (metric['coordinate_failures'] == metric['each_row_failures'] == metric['nonzero_error_on_exact_zero_rows'] == 0),
                    'Reported full-array strict error consistency')
        require(row['numerical']['captured_bmm_head0'] == row['numerical']['native_mm'], 'Actual captured/native shared-reference control')
        for arm in ARMS:
            screen = row['screen'][arm]
            ratio = row['timing'][arm]['median_ms'] / row['timing']['native_mm']['median_ms']
            require(ratio == screen['ratio_to_native_mm'], 'Actual median timing ratio')
            if ratio > plan['policy']['stop_slower_ratio']:
                require(screen == dict(status='STOPPED_CLEARLY_SLOWER', ratio_to_native_mm=ratio, numerical_gate_not_evaluated=True)
                        and arm not in row['numerical'], 'Clearly slower arm stopped before numerical evaluation')
            else:
                require(screen['status'] == 'SCREENED_AND_ASSESSED'
                        and screen['numerical_gate'] == row['numerical'][arm]['coordinate_and_each_row_gates_pass'], 'Original strict candidate gate')
        summaries.append(dict(name=row['name'], actual_head=0, timing=row['timing'], screen=row['screen'],
                              numerical=row['numerical']))
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    require(hwm <= 300 * 2**20 and time.monotonic() - began <= 120, 'Bounded CPU audit')
    result = dict(schema='e2b_attention_bmm_alignment_actual_FP32_readout_v1', status='ACTUAL_FP32_ARMS_STOPPED_CLEARLY_SLOWER',
        actual_receipt_and_declared_archives_pass=True, actual_owned_import_closure_complete=True,
        actual_owned_module_names=len(inventory), actual_owned_unique_files=len(files), owned_module_inventory=inventory,
        GPU_receipt=receipt, source_archive_count=len(set(manifest['source_sha256'].values())),
        operation_result_sha256=sha(JOB / 'worker/operation-result.json'), protected_original_policy=plan['policy'],
        source_bound_reported_full_array_metrics=True, independent_full_array_recompute=False,
        candidate_accuracy_not_evaluated_due_to_speed=True, numerical_qualification=False, controlled_performance=False,
        SFT_promotion=False, automatic_promotion=False, cases=summaries,
        precision_evidence='Archived source asserts matmul precision flags false for every candidate and restores all four flags in finally; actual inventory guard precedes arithmetic.',
        CPU_affinity=[46], peak_RSS_bytes=hwm, wall_seconds=time.monotonic() - began)
    original.write(output, result)
    print(json.dumps({k: result[k] for k in ('status', 'actual_owned_unique_files', 'peak_RSS_bytes', 'wall_seconds')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    assess(parser.parse_args().output)
