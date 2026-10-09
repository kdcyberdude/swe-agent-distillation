"""Default-off streamed launch-screen audit; byte changes remain reference-pending."""
import argparse
import ast
import hashlib
import math
import os
from pathlib import Path
import resource
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_launch_tuning_probe_v1 as worker
from e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_readout_v1 import byte_contract

original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_dQ_launch_tuning_resume_20261008_gpu1_v1'


def assess(output):
    began = time.monotonic()
    require,read,sha = original.require,original.read,original.sha
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One CPU/math1/emptyCUDA')
    ap,mf = [HERE/(worker.PREFIX+s) for s in ('admitted-plan-v1.json','manifest-v1.json')]
    plan,manifest = read(ap),read(mf)
    receipt,launch,runtime = [read(JOB/p) for p in ('receipt.json','launch.json','worker/operation-result.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150
        and runtime['completed'] is True and runtime['error'] is None,'Actual successful closure first')
    worker.base.prior.plan_contract(read(worker.PREP),plan)
    command = [str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',str(ap),'--output',str(JOB/'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['command'] == command[:-1]+['{output}']
        and receipt['gpus'] == launch['gpus'] == manifest['gpus'] == [1] and launch['uuids'] == [worker.UUID]
        and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
        and manifest['max_gpu_memory_mib'] == {'1':12288} and manifest['timeout_seconds'] == 150
        and manifest['environment'] == {} and manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True,'Exact GPU/CPU/resource invocation')
    require(read(JOB/'job.json') == manifest and read(JOB/'worker/executed-plan.json') == plan
        and launch['job_sha256'] == sha(mf) and launch['source_sha256'] == manifest['source_sha256']
        and manifest['source_sha256'] == {**plan['source_sha256'],str(ap):sha(ap)},'Exact executed source declarations')
    for path,digest in manifest['source_sha256'].items():require(sha(path) == digest,'Frozen live source/input/golden')
    for digest in set(manifest['source_sha256'].values()):require(sha(JOB/'sources'/digest) == digest,'Archived declared source/input/golden')
    require(worker.inverse(worker.source()) == worker.base.source()
        and hashlib.sha256(worker.source().encode()).hexdigest() == plan['source_fork_sha256'],'Exact original launch envelope inverse')
    inventory = runtime['owned_modules_before_arithmetic']
    require(inventory == runtime['owned_modules_at_exit'] == read(JOB/'worker/owned-module-inventory-before-arithmetic.json')
        and {r['path'] for r in inventory.values()} == set(plan['expected_runtime_owned_files']),'Complete actual owned import closure')
    for entry in inventory.values():require(entry['sha256'] == plan['source_sha256'][entry['path']] == sha(entry['path']),'Actual own-local module pin')
    require(runtime['schema'] == 'e2b_attention_grouped_dQ_launch_tuning_v1' and runtime['worker_sha256'] == sha(worker.__file__)
        and runtime['plan_sha256'] == sha(ap) and runtime['UUID'] == worker.UUID and runtime['physical_GPU'] == 1
        and runtime['capability'] == [12,0] and runtime['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 1
        and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
        and runtime['Torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
        and runtime['worker_seconds'] <= 120 and runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= 11*2**30
        and runtime['peak_RSS_bytes'] <= 16*2**30 and runtime['precision_flags_restored'] is True
        and runtime['precision_flags_false_during_arithmetic_source_guarded'] is True
        and runtime['launch_variants'] == [list(v) for v in worker.VARIANTS] and runtime['grouped_M'] == [1]
        and runtime['new_GPU_F64_contractions'] == runtime['CPU_F64_contractions'] == runtime['F64_array_reads'] == 0,'Actual caps/precision/zero reference work')
    require(all(runtime[k] is False for k in ('actual_uncaptured_heads_repeated','controlled_timing','complete_attention_VJP_or_SFT_accuracy','quality_qualified','automatic_promotion')),'Actual operation-only scope')
    case = worker.capture_cases(plan)[0]
    require(len(runtime['cases']) == 1,'Exactly one actual dQ case')
    row = runtime['cases'][0]
    require(row['name'] == case['name'] and row['original_capture'] == case['proof'] and row['actual_heads'] == list(range(8))
        and row['original_A_metadata'] == case['tensors']['A'] and row['original_B_metadata'] == case['tensors']['B']
        and row['reused_BF16_outputs'] == plan['golden_outputs'][case['name']]
        and row['warps4_stages2_is_qualified_control_timing_alias'] is True and row['new_numerical_or_F64_recomputation'] is False,'Actual native incoming/operand/golden provenance')
    arms = {'warps'+str(w)+'_stages'+str(s) for w,s in worker.VARIANTS}
    require(set(row['timing']) == arms|{'native_bmm','qualified_M1_control'} and set(row['screen']) == arms
        and set(row['exact_output_regression']) == arms|{'native_bmm_saved_control','qualified_M1_control'},'All six declared launches and both controls')
    for timing in row['timing'].values():
        samples = timing['samples_ms']
        require(len(samples) == 3 and all(math.isfinite(v) and v > 0 for v in samples)
            and timing['median_ms'] == sorted(samples)[1] and timing['includes_materialization_and_crop'] is True,'Warm1/repeats3 output allocation timing')
    require(row['timing']['warps4_stages2'] == row['timing']['qualified_M1_control'],'Qualified control timing reused only as declared alias')
    for record in row['exact_output_regression'].values():byte_contract(record)
    require(row['exact_output_regression']['qualified_M1_control']['exact_BF16_bytes'],'Qualified control preserves all8 bytes')
    best = min(row['timing']['native_bmm']['median_ms'],row['timing']['qualified_M1_control']['median_ms'])
    expected_retained = set()
    for warps,stages in worker.VARIANTS:
        arm = 'warps'+str(warps)+'_stages'+str(stages)
        screen,regression,timing = row['screen'][arm],row['exact_output_regression'][arm],row['timing'][arm]
        fast = timing['median_ms'] < min(row['timing']['native_bmm']['median_ms'],row['timing']['qualified_M1_control']['median_ms'])
        slow = timing['median_ms'] > 1.10*best
        require(screen['best_seen_before_ms'] == best and screen['ratio_to_best_seen_before'] == timing['median_ms']/best
            and screen['ratio_to_native_bmm'] == timing['median_ms']/row['timing']['native_bmm']['median_ms']
            and screen['ratio_to_qualified_M1'] == timing['median_ms']/row['timing']['qualified_M1_control']['median_ms']
            and screen['exact_output_regression_evaluated'] is True
            and screen['exact_BF16_bytes'] == screen['prior_strict_gates_inherited'] == regression['exact_BF16_bytes']
            and screen['provisional_strict_saved_reference_accuracy_required'] == (not regression['exact_BF16_bytes'])
            and screen['faster_than_both_controls'] == fast and screen['byte_change_automatically_disqualifies'] is False
            and screen['strict_accuracy_newly_evaluated'] is False,'Real timing ratios, unchanged original gates and provisional byte-change scope')
        expected_status = 'STOPPED_CLEARLY_SLOWER' if slow else 'SCREENED_AND_BYTE_REGRESSED' if regression['exact_BF16_bytes'] else 'PROVISIONAL_BYTES_CHANGED_ACCURACY_PENDING'
        require(screen['status'] == expected_status and screen['measured_alias'] == ('qualified_M1_control' if (warps,stages) == (4,2) else None),'Original stop classification/control alias')
        best = min(best,timing['median_ms'])
        if fast and not regression['exact_BF16_bytes']:expected_retained.add(arm)
    retained = row['retained_faster_provisional_BF16_outputs']
    require(set(retained) == expected_retained,'Every faster byte-changing arm retained; no generated output selected')
    retained_bytes = 0
    for arm,record in retained.items():
        path = Path(record['path'])
        require(path == JOB/'worker'/(arm+'-actual8-provisional-BF16-bits.npy') and sha(path) == record['sha256']
            and path.stat().st_size == record['bytes'] and record['dtype'] == 'uint16_BF16_bits'
            and record['shape'] == [8,7437,512] and record['stride'] == [7437*512,512,1]
            and record['actual_heads'] == list(range(8)) and record['original_capture'] == case['proof']
            and record['outside_timed_windows'] is True and record['strict_saved_reference_accuracy_pending'] is True,'Retained actual provisional BF16 bytes and fixture binding')
        with path.open('rb') as stream:
            require(stream.read(8) == b'\x93NUMPY\x01\x00','Bounded saved nonpickle NPY version1')
            size = int.from_bytes(stream.read(2),'little')
            require(0 < size <= 65536,'Bounded saved NPY header')
            header = ast.literal_eval(stream.read(size).decode().strip())
            require(header == dict(descr='<u2',fortran_order=False,shape=(8,7437,512))
                and path.stat().st_size == stream.tell()+2*8*7437*512,'Complete actual eight-head output payload')
        retained_bytes += record['bytes']
    require(retained_bytes <= 512*2**20,'Bounded future reference reuse outputs')
    compiled,compiled_bytes = read(JOB/'worker/compiled-kernel-metadata.json'),0
    require(set(compiled) == {'warps'+str(w)+'-stages'+str(s) for w,s in worker.VARIANTS},'Every actual six launch kernel retained')
    for warps,stages in worker.VARIANTS:
        meta = compiled['warps'+str(warps)+'-stages'+str(stages)]
        require(meta['source_path'] == str(Path(worker.base.kernels.__file__)) and meta['source_sha256'] == plan['frozen_kernel']['source_sha256']
            and meta['target_arch'] == 120 and meta['num_warps'] == warps and meta['requested_num_stages'] == stages
            and meta['n_regs'] >= 0 and meta['n_spills'] >= 0 and meta['shared_bytes'] >= 0 and set(meta['artifacts']) == {'ptx','cubin'},'Actual compiled resources/stage requests/frozen source')
        for kind,link in meta['artifacts'].items():
            path = Path(link['path'])
            require(path.parent == JOB/'worker' and path.suffix == '.'+kind and link['sha256'] == sha(path) and link['bytes'] == path.stat().st_size > 0,'Independent actual compiled bytes/hash')
            compiled_bytes += link['bytes']
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    require(compiled_bytes <= 16*2**20 and hwm <= 300*2**20 and time.monotonic()-began <= 120
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Bounded stream-only CPU launch audit')
    result = dict(status='ACTUAL_DQ_SIX_LAUNCH_SOURCE_AND_BYTE_AUDIT_PASS',GPU_receipt=receipt,cases=runtime['cases'],
        own_import_closure_verified=True,live_and_archived_sources_inputs_verified=True,compiled_kernel_metadata=compiled,
        compiled_binary_bytes=compiled_bytes,retained_faster_provisional_output_bytes=retained_bytes,
        original_strict_gates_inherited_only_for_exact_bytes=True,byte_changing_candidates_need_saved_reference_accuracy=sorted(expected_retained),
        byte_changes_automatically_disqualify=False,new_F64_contractions=0,F64_array_reads=0,new_numerical_checks=False,
        measured_active_occupancy_or_hardware_ceiling=False,full_training_or_geometry_qualification=False,
        CPU_affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began)
    original.write(output,result)
    print(original.json.dumps(dict(status=result['status'],peak_RSS_bytes=hwm,wall_seconds=result['wall_seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.output,'Fresh explicit result required')
        assess(args.output)
