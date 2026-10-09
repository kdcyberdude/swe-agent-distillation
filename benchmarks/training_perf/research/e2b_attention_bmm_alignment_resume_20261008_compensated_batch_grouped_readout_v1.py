"""Default-off stdlib audit of grouped visit order, saved-output bytes and sources."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import resource
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_probe_v1 as worker

HERE,ROOT,original = worker.HERE,worker.ROOT,worker.original
PREFIX = 'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-grouped-'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_grouped_resume_20261008_gpu1_v1'


def byte_contract(record):
    original.require(record['all_actual_heads'] == list(range(8)) and record['finite'] is True
        and len(record['per_head_mismatches']) == 8
        and all(isinstance(n,int) and 0 <= n <= 7437*512 for n in record['per_head_mismatches'])
        and record['total_mismatches'] == sum(record['per_head_mismatches'])
        and record['exact_BF16_bytes'] == (record['total_mismatches'] == 0),'Complete all8 exact-byte regression')
    coordinates = record['first32_mismatch_coordinates']
    original.require(len(coordinates) == min(32,record['total_mismatches']) and len({(r['head'],r['row'],r['column']) for r in coordinates}) == len(coordinates),
        'Bounded distinct mismatch witnesses')
    for row in coordinates:
        original.require(0 <= row['head'] < 8 and 0 <= row['row'] < 7437 and 0 <= row['column'] < 512
            and 0 <= row['actual_BF16_bits'] <= 65535 and 0 <= row['expected_BF16_bits'] <= 65535
            and row['actual_BF16_bits'] != row['expected_BF16_bits'],'Actual mismatch bit coordinates')


def assess(output):
    began = time.monotonic()
    require,read,sha = original.require,original.read,original.sha
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One CPU/math1/emptyCUDA')
    ap,mf = [HERE/(PREFIX+s) for s in ('admitted-plan-v1.json','manifest-v1.json')]
    plan,manifest = read(ap),read(mf)
    receipt,launch,runtime = [read(JOB/p) for p in ('receipt.json','launch.json','worker/operation-result.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150
        and runtime['completed'] is True and runtime['error'] is None,'Actual successful closure first')
    worker.prior.plan_contract(read(worker.PREP),plan)
    command = [str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',str(ap),'--output',str(JOB/'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['command'] == command[:-1]+['{output}']
        and receipt['gpus'] == launch['gpus'] == manifest['gpus'] == [1] and launch['uuids'] == [worker.UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES'] == worker.UUID,'Exact physical invocation')
    require(manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment'] == {}
        and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
        and manifest['max_gpu_memory_mib'] == {'1':12288} and manifest['timeout_seconds'] == 150,'Exact bounded resources')
    require(read(JOB/'job.json') == manifest and read(JOB/'worker/executed-plan.json') == plan
        and launch['job_sha256'] == sha(mf) and launch['source_sha256'] == manifest['source_sha256']
        and manifest['source_sha256'] == {**plan['source_sha256'],str(ap):sha(ap)},'Exact executed source closure')
    for path,digest in manifest['source_sha256'].items():require(sha(path) == digest,'Frozen live source/input/golden changed')
    for digest in set(manifest['source_sha256'].values()):require(sha(JOB/'sources'/digest) == digest,'Archived declared source/input/golden changed')
    require(worker.inverse(worker.source()) == worker.prior.source()
        and worker.prior.inverse(worker.inverse(worker.source())) == worker.prior.prior.original_run_source()
        and hashlib.sha256(worker.source().encode()).hexdigest() == plan['source_fork_sha256'],'Frozen operation-envelope inverse')
    inventory = runtime['owned_modules_before_arithmetic']
    require(inventory == runtime['owned_modules_at_exit'] == read(JOB/'worker/owned-module-inventory-before-arithmetic.json')
        and {v['path'] for v in inventory.values()} == set(plan['expected_runtime_owned_files']),'Complete actual own-local module closure')
    for entry in inventory.values():require(plan['source_sha256'].get(entry['path']) == entry['sha256'] == sha(entry['path']),'Actual import pin')
    require(runtime['schema'] == 'e2b_attention_bmm_alignment_grouped_batch_operation_v1'
        and runtime['worker_sha256'] == sha(worker.__file__) and runtime['plan_sha256'] == sha(ap)
        and runtime['UUID'] == worker.UUID and runtime['physical_GPU'] == 1 and runtime['capability'] == [12,0]
        and runtime['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 1
        and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
        and runtime['Torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
        and runtime['worker_seconds'] <= 120 and runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= 11*2**30
        and runtime['peak_RSS_bytes'] <= 16*2**30 and runtime['precision_flags_restored'] is True
        and runtime['precision_flags_false_during_arithmetic_source_guarded'] is True
        and runtime['compensated_launch_configuration'] == worker.CONFIG and runtime['grouped_M'] == [1,4,8]
        and runtime['new_GPU_F64_contractions'] == runtime['CPU_F64_contractions'] == runtime['F64_array_reads'] == runtime['reference_reuses'] == 0
        and runtime['actual_launched_kernel_metadata_exhaustive_for_fixed_arms'] is True,'Actual identity/flags/caps/no reference work')
    require(runtime['device_reported_L2_cache_bytes'] is None or isinstance(runtime['device_reported_L2_cache_bytes'],int)
        and runtime['device_reported_L2_cache_bytes'] > 0,'Device-reported L2 or explicit unavailable')
    require(len(set(runtime['inherited_leases'])) == 2 and all(n >= 3 for n in runtime['inherited_leases'])
        and all(runtime[k] is False for k in ('actual_uncaptured_heads_repeated','controlled_timing','complete_attention_VJP_or_SFT_accuracy','quality_qualified','automatic_promotion')),'Leased operation scope')
    cases = worker.prior.capture_cases(plan)
    require(len(runtime['cases']) == 2 and [r['name'] for r in runtime['cases']] == list(worker.CONFIG),'Both actual whole8 contractions')
    summaries = []
    for row,case in zip(runtime['cases'],cases):
        require(row['original_capture'] == case['proof'] and row['actual_heads'] == list(range(8))
            and row['represented_inputs_and_incoming_from_actual_capture'] is True
            and row['original_A_metadata'] == case['tensors']['A'] and row['original_B_metadata'] == case['tensors']['B']
            and row['reused_BF16_outputs'] == plan['golden_outputs'][row['name']],'Actual represented operands/golden provenance')
        arms = {'old_batch_control','grouped_M1','grouped_M4','grouped_M8'}
        require(set(row['timing']) == arms|{'native_bmm'} and set(row['screen']) == arms
            and set(row['exact_output_regression']) == arms|{'native_bmm_saved_control'},'All declared arms retained')
        for timing in row['timing'].values():
            samples = timing['samples_ms']
            require(len(samples) == 3 and all(math.isfinite(v) and v > 0 for v in samples)
                and timing['median_ms'] == sorted(samples)[1] and timing['includes_materialization_and_crop'] is True,'Warm1/repeats3 complete output allocation timing')
        for record in row['exact_output_regression'].values():byte_contract(record)
        require(row['exact_output_regression']['old_batch_control']['exact_BF16_bytes'],'Original qualified batch bytes preserved')
        for arm in arms:
            screen,regression = row['screen'][arm],row['exact_output_regression'][arm]
            ratio = row['timing'][arm]['median_ms']/row['timing']['native_bmm']['median_ms']
            require(screen['ratio_to_native_bmm'] == ratio and screen['exact_output_regression_evaluated'] is True
                and screen['exact_BF16_bytes'] == screen['prior_strict_gates_inherited'] == regression['exact_BF16_bytes']
                and screen['status'] == ('STOPPED_CLEARLY_SLOWER' if ratio > 1.10 else 'SCREENED_AND_BYTE_REGRESSED'),'Original performance stop and exact gate inheritance')
        summaries.append(dict(name=row['name'],timing=row['timing'],screen=row['screen'],exact_output_regression=row['exact_output_regression']))
    compiled,compiled_bytes = read(JOB/'worker/compiled-kernel-metadata.json'),0
    require(set(compiled) == {prefix+name for prefix in ('old-batch-','grouped-M1-','grouped-M4-','grouped-M8-') for name in worker.CONFIG},'All8 fixed-arm actual compiled kernels retained')
    for name,meta in compiled.items():
        source = Path(worker.prior.kernels.__file__) if name.startswith('old-batch-') else Path(worker.kernels.__file__)
        require(meta['source_path'] == str(source) and meta['source_sha256'] == plan['source_sha256'][str(source)]
            and meta['target_arch'] == 120 and meta['num_warps'] == 4 and meta['n_regs'] >= 0 and meta['n_spills'] >= 0
            and meta['shared_bytes'] >= 0 and set(meta['artifacts']) == {'ptx','cubin'},'Compiled identity/resources/source')
        for kind,link in meta['artifacts'].items():
            path = Path(link['path'])
            require(path.parent == JOB/'worker' and path.suffix == '.'+kind and link['sha256'] == sha(path)
                and link['bytes'] == path.stat().st_size > 0,'Retained binary independent hash/bytes')
            compiled_bytes += link['bytes']
    require(compiled_bytes <= 16*2**20 and all(n not in sys.modules for n in ('torch','numpy','triton')),'Bounded binary retention and stdlib audit')
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    require(hwm <= 300*2**20 and time.monotonic()-began <= 120,'Bounded stream-only CPU audit')
    result = dict(status='ACTUAL_GROUPED8_SOURCE_AND_BYTE_AUDIT_PASS',actual_GPU_receipt=receipt,
        source_and_archived_inputs_verified=True,actual_owned_source_closure_complete=True,all_declared_arms_byte_regressed=True,
        exact_original_inner_arithmetic_inverse_proof=plan['arithmetic_inverse_proof'],cases=summaries,
        device_reported_L2_cache_bytes=runtime['device_reported_L2_cache_bytes'],compiled_kernel_metadata=compiled,
        compiled_binary_bytes=compiled_bytes,new_F64_contractions=0,F64_array_reads=0,numerical_gate_recomputation=False,
        inherited_strict_gates_only_for_exact_output_matches=True,native_and_prior_timing_are_diagnostics=True,
        inherited_prior_sequential_JIT_coverage_unestablished=True,controlled_performance=False,
        full_geometry_qualification=False,complete_attention_VJP=False,training_quality_qualified=False,SFT_promotion=False,
        CPU_affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began)
    original.write(output,result)
    print(original.json.dumps(dict(status=result['status'],wall_seconds=result['wall_seconds'],peak_RSS_bytes=hwm)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.output,'Fresh explicit result required')
        assess(args.output)
