"""Prospective actual8-head audit with independent streamed NumPy head metrics."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_probe_v1 as worker
from e2b_attention_bmm_alignment_resume_20261008_compensated_broad_readout import reference_header,metric_contract,payload_head_sha

original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
PREFIX = 'e2b-attention-bmm-alignment-resume-20261008-'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_resume_20261008_gpu1_v1'


def output_header(path):
    with Path(path).open('rb') as stream:
        original.require(stream.read(6) == b'\x93NUMPY','Actual BF16 bits NPY magic')
        version = stream.read(2)
        original.require(version in (b'\x01\x00',b'\x02\x00',b'\x03\x00'),'Non-pickle bits array version')
        size = int.from_bytes(stream.read(2 if version == b'\x01\x00' else 4),'little')
        original.require(0 < size <= 65536,'Bounded BF16 array header')
        header = ast.literal_eval(stream.read(size).decode('utf8').strip())
        original.require(header == dict(descr='<u2',fortran_order=False,shape=(8,7437,512))
            and Path(path).stat().st_size == stream.tell()+2*8*7437*512,'Complete contiguous represented BF16 bits archive')


def assess(output):
    began = time.monotonic()
    require,read,sha = original.require,original.read,original.sha
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'OneCPU/emptyCUDA/math1')
    ap,mf = [HERE/(PREFIX+'compensated-batch'+s) for s in ('-admitted-plan-v1.json','-manifest-v1.json')]
    plan,manifest = read(ap),read(mf)
    receipt,launch,runtime = [read(JOB/p) for p in ('receipt.json','launch.json','worker/operation-result.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150
        and runtime['completed'] is True and runtime['error'] is None,'Successful actual closure first')
    worker.plan_contract(read(worker.PREP),plan)
    executable = plan['CPU_readout']['executable']
    require(Path(sys.executable).resolve() == Path(executable['path']).resolve()
        and sha(executable['path']) == executable['sha256'],'Pinned executable venv for NumPy CPU audit')
    require(plan['policy'] == json.loads(json.dumps(worker.POLICY)),'Original per-head numerical budget')
    command = [str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',str(ap),'--output',str(JOB/'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['command'] == command[:-1]+['{output}']
        and manifest['gpus'] == receipt['gpus'] == launch['gpus'] == [1] and launch['uuids'] == [worker.UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES'] == worker.UUID,'Exact physical G1 invocation')
    require(manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
        and manifest['max_gpu_memory_mib'] == {'1':12288} and manifest['timeout_seconds'] == 150
        and manifest['environment'] == {} and manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True,'Declared resources/timing scope')
    require(read(JOB/'job.json') == manifest and read(JOB/'worker/executed-plan.json') == plan
        and launch['job_sha256'] == sha(mf) and launch['source_sha256'] == manifest['source_sha256']
        and manifest['source_sha256'] == {**plan['source_sha256'],str(ap):sha(ap)},'Exact executed/source closure')
    for path,digest in manifest['source_sha256'].items():require(sha(path) == digest,'Frozen live source/input/reference changed')
    for digest in set(manifest['source_sha256'].values()):require(sha(JOB/'sources'/digest) == digest,'Archived declared source/reference changed')
    require(worker.inverse(worker.source()) == worker.prior.original_run_source()
        and __import__('hashlib').sha256(worker.source().encode()).hexdigest() == plan['source_fork_sha256'],'Original-envelope inverse')
    inventory = runtime['owned_modules_before_arithmetic']
    require(inventory == runtime['owned_modules_at_exit'] == read(JOB/'worker/owned-module-inventory-before-arithmetic.json'),'Actual owned modules unchanged')
    expected = {str(HERE/p) for p in ('e2b_attention_bmm_alignment_resume_20261008_compensated_batch_probe_v1.py',
        'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_kernel_v1.py','e2b_attention_bmm_alignment_resume_20261008_compensated_broad.py',
        'e2b_attention_bmm_alignment_resume_20261008_capture.py','e2b_attention_bmm_alignment_resume_20261008_capture_allheads_v3.py',
        'e2b_attention_bmm_alignment_resume_20261008_operation.py','e2b_attention_bmm_alignment_resume_20261008_fp32.py',
        'e2b_attention_bmm_alignment_resume_20261008_fp32_v2.py','e2b_attention_bmm_alignment_resume_20261008_compensated.py',
        'e2b_attention_bmm_alignment_resume_20261008_compensated16.py','e2b_actor_density_v1.py','e2b_owner_snapshot_v2.py',
        'e2b_query_tiled_attention_operation_resume_20261008.py','e2b_query_tiled_attention_readout_resume_20261008.py',
        'e2b_gelu_product_backward_readout_resume_20261008.py','sft31_attention_tail_audit_v1.py','sft31_sdpa_fp64_reference_v1.py')}
    expected.update(str(ROOT/p) for p in ('benchmarks/gpu_setup/run.py','benchmarks/training_perf/gpu_queue.py'))
    require({r['path'] for r in inventory.values()} == expected and len(inventory) == 20,'All19 actual owned files/20 names')
    for entry in inventory.values():require(plan['source_sha256'].get(entry['path']) == entry['sha256'] == sha(entry['path']),'Actual owned import pin')
    require(runtime['schema'] == 'e2b_attention_bmm_alignment_batch_operation_v1'
        and runtime['worker_sha256'] == sha(worker.__file__) and runtime['plan_sha256'] == sha(ap)
        and runtime['UUID'] == worker.UUID and runtime['physical_GPU'] == 1 and runtime['capability'] == [12,0]
        and runtime['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 1
        and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
        and runtime['Torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
        and runtime['worker_seconds'] <= 120 and runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= 11*2**30
        and runtime['peak_RSS_bytes'] <= 16*2**30 and runtime['precision_flags_restored'] is True
        and runtime['precision_flags_false_during_arithmetic_source_guarded'] is True
        and runtime['compensated_launch_configuration'] == worker.CONFIG
        and runtime['new_GPU_F64_contractions'] == runtime['CPU_F64_contractions'] == 0 and runtime['reference_reuses'] == 16
        and runtime['sequential_control_includes_final_stack_allocation_and_copy'] is True,'Actual identity/precision/caps/reuse')
    require(len(set(runtime['inherited_leases'])) == 2 and all(n >= 3 for n in runtime['inherited_leases'])
        and all(runtime[k] is False for k in ('actual_uncaptured_heads_repeated','controlled_timing','complete_attention_VJP_or_SFT_accuracy','quality_qualified','automatic_promotion')),'Lease and operation-only scope')
    cases = worker.capture_cases(plan)
    require([r['name'] for r in runtime['cases']] == list(worker.prior.NAMES),'Exactly both native8-head operations')
    heads = {str(h) for h in range(8)}
    import numpy as np
    from e2b_query_tiled_attention_readout_resume_20261008 import summarize
    import e2b_gelu_product_backward_readout_resume_20261008
    import sft31_sdpa_fp64_reference_v1
    import sft31_attention_tail_audit_v1
    require(np.__version__ == plan['CPU_readout']['NumPy_version'],'Pinned numerical reader package version')
    CPU_inventory = worker.prior.capture.guard_owned_modules(plan)
    references,hash_cache,independent,outputs,output_bytes = {},{},{},{},0
    for row,case in zip(runtime['cases'],cases):
        require(row['actual_heads'] == list(range(8)) and row['original_capture'] == case['proof']
            and row['original_A_metadata'] == case['tensors']['A'] and row['original_B_metadata'] == case['tensors']['B']
            and row['represented_inputs_and_incoming_from_actual_capture'] is True,'Exact actual8-head metadata/strides')
        require(set(row['timing']) == {'native_bmm','batched_hybrid','sequential_hybrid_control'}
            and set(row['screen']) == {'batched_hybrid','sequential_hybrid_control'},'Every declared native/batch/sequential arm')
        for measure in row['timing'].values():require(len(measure['samples_ms']) == 3 and all(math.isfinite(x) and x > 0 for x in measure['samples_ms'])
            and measure['median_ms'] == sorted(measure['samples_ms'])[1] and measure['includes_materialization_and_crop'] is True,'Allocation-inclusive actual timings')
        for metrics in row['numerical'].values():
            require(set(metrics) == heads,'All8 original head budgets assessed independently')
            for metric in metrics.values():metric_contract(metric,7437)
        for arm in ('batched_hybrid','sequential_hybrid_control'):
            ratio = row['timing'][arm]['median_ms']/row['timing']['native_bmm']['median_ms']
            screen = row['screen'][arm]
            require(screen['ratio_to_native_bmm'] == ratio,'Actual batch median ratio')
            if ratio > 1.10:require(screen == dict(status='STOPPED_CLEARLY_SLOWER',ratio_to_native_bmm=ratio,numerical_gate_not_evaluated=True)
                and arm not in row['numerical'],'Slower arm accuracy remains unevaluated')
            else:require(screen['status'] == 'SCREENED_AND_ASSESSED' and screen['numerical_gate'] == worker.all_heads_pass(row['numerical'][arm]),'All8 unchanged strict candidate gates')
        require(row['reused_F64_references'] == plan['references'][row['name']] and set(row['reused_F64_references']) == heads,'All8 saved references reused without exclusions')
        require(set(row['retained_BF16_outputs']) == {'native_bmm','batched_hybrid'},'Both actual output arms retained')
        mapped = {}
        for arm,artifact in row['retained_BF16_outputs'].items():
            path = JOB/'worker'/(row['name']+'-'+arm+'-BF16-bits.npy')
            require(artifact == dict(path=str(path),sha256=sha(path),dtype='uint16_BF16_bits',shape=[8,7437,512],
                stride=[7437*512,512,1],actual_heads=list(range(8)),original_capture=case['proof'],outside_timed_windows=True),'Exact actual BF16 output provenance')
            output_header(path)
            mapped[arm] = np.load(path,mmap_mode='r',allow_pickle=False)
            require(mapped[arm].dtype == np.uint16 and mapped[arm].shape == (8,7437,512),'Actual mmap BF16 output bits')
            outputs[row['name']+'-'+arm] = artifact
            output_bytes += path.stat().st_size
        independent[row['name']] = {arm:{} for arm in mapped}
        for head,ref in row['reused_F64_references'].items():
            require(ref['sha256'] == sha(ref['path']) and ref['actual_fixture'] == case['proof'] and ref['actual_fixture_rank'] == 1
                and ref['actual_head'] == int(head) and ref['shape'] == [7437,512] and ref['dtype'] == 'float64','Exact saved actual reference')
            reference_header(ref['path'],7437)
            for key in ('A','B'):require(ref['represented_'+key+'_sha256'] == payload_head_sha(case['proof']['path'],case['tensors'][key],key,int(head),hash_cache),'Exact actual head/reference bytes')
            references[row['name']+'-head'+head] = ref
            reference = np.load(ref['path'],mmap_mode='r',allow_pickle=False)
            require(reference.dtype == np.float64 and reference.shape == (7437,512),'Exact existing mmap F64 reference')
            for arm,bits in mapped.items():
                metric = summarize(reference,bits[int(head)])
                metric_contract(metric,7437)
                independent[row['name']][arm][head] = metric
                if arm in row['numerical']:
                    require(metric['coordinate_and_each_row_gates_pass'] == row['numerical'][arm][head]['coordinate_and_each_row_gates_pass'],
                        'Independent and reported original strict gate agreement')
            del reference
        del mapped
    require(output_bytes <= plan['policy']['BF16_output_archive_cap_bytes'] == 256*2**20,'Bounded actual output retention')
    compiled_path = JOB/'worker/compiled-kernel-metadata.json'
    compiled,compiled_bytes = read(compiled_path),0
    require(set(compiled) == {kind+name+'-N7437' for kind in ('batch-','sequential-') for name in worker.prior.NAMES},'Every actually launched kernel retained')
    for name,meta in compiled.items():
        source = Path(worker.kernels.__file__) if name.startswith('batch-') else Path(worker.prior.kahan.__file__ if 'forward-AV' in name else worker.prior.neumaier.__file__)
        require(meta['source_path'] == str(source) and meta['source_sha256'] == plan['source_sha256'][str(source)]
            and meta['target_arch'] == 120 and meta['num_warps'] == 4 and meta['n_regs'] >= 0 and meta['n_spills'] >= 0
            and meta['shared_bytes'] >= 0 and set(meta['artifacts']) == {'ptx','cubin'},'Actual compiled resources/source')
        for kind,link in meta['artifacts'].items():
            path = Path(link['path'])
            require(path.parent == JOB/'worker' and path.suffix == '.'+kind and link['sha256'] == sha(path)
                and link['bytes'] == path.stat().st_size > 0,'Independent retained binary SHA/bytes')
            compiled_bytes += link['bytes']
    require(compiled_bytes <= 16*2**20,'Compiled artifact cap')
    candidate_pass = all(worker.all_heads_pass(metrics['batched_hybrid']) for metrics in independent.values())
    require(all(n not in sys.modules for n in ('torch','triton')),'CPU NumPy metrics only; no GPU or reference GEMMs')
    require(CPU_inventory == worker.prior.capture.guard_owned_modules(plan),'Owned numerical reader helpers remain frozen')
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    require(hwm <= 512*2**20 and time.monotonic()-began <= 120,'Bounded streamed independent audit')
    result = dict(schema='e2b_attention_actual_batch_readout_v1',status='ACTUAL8_HEAD_BATCH_STRICT_GATES_PASS' if candidate_pass else 'ACTUAL8_HEAD_BATCH_NOT_QUALIFIED',
        actual_receipt_and_declared_archives_pass=True,actual_owned_import_closure_complete=True,owned_module_inventory=inventory,GPU_receipt=receipt,
        operation_result_sha256=sha(JOB/'worker/operation-result.json'),source_bound_reported_full_array_metrics=True,independent_full_array_recompute=True,
        protected_original_per_head_policy=plan['policy'],all16_actual_head_case_gates_pass=candidate_pass,cases=runtime['cases'],
        independent_per_head_numerical=independent,retained_BF16_outputs=outputs,retained_BF16_output_bytes=output_bytes,
        independent_reference_array_recompute=False,CPU_reference_GEMMs=0,CPU_owned_module_inventory=CPU_inventory,NumPy_version=np.__version__,
        reused_references=references,new_F64_contractions=0,actual_reference_head_byte_bindings_verified=True,
        compiled_kernel_metadata=compiled,compiled_binary_bytes=compiled_bytes,binary_hash_independent_recompute=True,
        complete_attention_VJP=False,full_geometry_qualification=False,training_quality_qualified=False,controlled_performance=False,
        SFT_promotion=False,automatic_promotion=False,CPU_affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began)
    original.write(output,result)
    print(json.dumps(dict(status=result['status'],all16_actual_head_case_gates_pass=candidate_pass,peak_RSS_bytes=hwm,wall_seconds=result['wall_seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    assess(parser.parse_args().output)
