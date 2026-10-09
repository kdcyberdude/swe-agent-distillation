"""Bounded stdlib audit of actual18case hybrid, references and retained binaries."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_broad as worker

original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_broad_hybrid_resume_20261008_gpu1_v1'
PREFIX = 'e2b-attention-bmm-alignment-resume-20261008-'


def payload_head_sha(path,meta,key,head,cache):
    with Path(path).open('rb') as stream:
        count = int.from_bytes(stream.read(8),'little')
        original.require(0 < count <= 65536,'Bounded original tensor header')
        entry = json.loads(stream.read(count))[key]
        original.require(entry['dtype'] == 'BF16' and entry['shape'] == meta['represented_shape'],'Original represented tensor header')
        start,end = entry['data_offsets']
        original.require(end-start == 2*math.prod(entry['shape']),'Original complete represented tensor bytes')
        size = 2*math.prod(meta['shape'][1:])
        offset = start + (head*size if meta['representation'] == 'all_actual_heads' else 0)
        original.require(offset+size <= end,'Actual head lies inside represented native tensor')
        binding = (str(path),offset,size)
        if binding in cache:
            return cache[binding]
        stream.seek(8+count+offset)
        digest,left = hashlib.sha256(),size
        while left:
            block = stream.read(min(2**20,left))
            original.require(block,'Truncated represented native head')
            digest.update(block)
            left -= len(block)
        cache[binding] = digest.hexdigest()
        return cache[binding]


def reference_header(path,n):
    with Path(path).open('rb') as stream:
        original.require(stream.read(6) == b'\x93NUMPY','Actual reference NPY magic')
        version = stream.read(2)
        original.require(version in (b'\x01\x00',b'\x02\x00',b'\x03\x00'),'Non-pickle array version')
        size = int.from_bytes(stream.read(2 if version == b'\x01\x00' else 4),'little')
        original.require(0 < size <= 65536,'Bounded reference header')
        header = ast.literal_eval(stream.read(size).decode('utf8').strip())
        original.require(header == dict(descr='<f8',fortran_order=False,shape=(n,512))
            and Path(path).stat().st_size == stream.tell()+8*n*512,'Complete exact F64 reference array')


def metric_contract(metric,n):
    original.require(metric['elements'] == n*512
        and sum(metric['error_over_budget_histogram']['counts']) == metric['elements']
        and len(metric['first32_strict_outliers']) == min(32,metric['coordinate_failures'])
        and metric['coordinate_and_each_row_gates_pass'] ==
            (metric['coordinate_failures'] == metric['each_row_failures'] == metric['nonzero_error_on_exact_zero_rows'] == 0),
        'Reported full-array error distributions and original strict gates')
    for outlier in metric['first32_strict_outliers']:
        original.require(outlier['absolute_error'] > outlier['coordinate_budget'],'Actual significant coordinate outlier')


def assess(output):
    began = time.monotonic()
    read,sha,require = original.read,original.sha,original.require
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU46/math1/emptyCUDA')
    ap,mf = [HERE/(PREFIX+'compensated-broad'+s) for s in ('-admitted-plan-v1.json','-manifest-v1.json')]
    require(sha(ap) == '3df6530eee364ef1da31c073db99755b2eb2a38f8d81ddad646a8c8f26a79939'
        and sha(mf) == '2d99332dcccaa8ebec934bd5c6b1537d5e70599bb0617d4007ded9154aa2c937','Exact root actual AP/MF')
    plan,manifest = read(ap),read(mf)
    receipt,launch,runtime = [read(JOB/p) for p in ('receipt.json','launch.json','worker/operation-result.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 270
        and runtime['completed'] is True and runtime['error'] is None,'Successful closed actual operation')
    worker.plan_contract(read(worker.PREP),plan)
    require(plan['policy'] == json.loads(json.dumps(worker.POLICY)),'Original unchanged numerical and cost policy')
    require(read(JOB/'job.json') == manifest and read(JOB/'worker/executed-plan.json') == plan,'Actual executed plan and manifest')
    command = [str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',str(ap),'--output',str(JOB/'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['command'] == command[:-1]+['{output}']
        and manifest['gpus'] == receipt['gpus'] == launch['gpus'] == [1] and launch['uuids'] == [worker.UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES'] == worker.UUID,'Actual exact command and physical G1')
    require(manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
        and manifest['max_gpu_memory_mib'] == {'1':12288} and manifest['timeout_seconds'] == 270
        and manifest['environment'] == {} and manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True,'Actual declared resource/timing scope')
    require(launch['job_sha256'] == sha(mf) and launch['source_sha256'] == manifest['source_sha256']
        and manifest['source_sha256'] == {**plan['source_sha256'],str(ap):sha(ap)},'Exact declared source closure')
    for path,digest in manifest['source_sha256'].items():
        require(sha(path) == digest,'Declared live source/input changed: '+path)
    for digest in set(manifest['source_sha256'].values()):
        require(sha(JOB/'sources'/digest) == digest,'Declared archived source/input changed')
    require(worker.inverse(worker.source()) == worker.original_run_source()
        and hashlib.sha256(worker.source().encode()).hexdigest() == plan['source_fork_sha256'],'Exact executed head/geometry envelope inverse')
    inventory = runtime['owned_modules_before_arithmetic']
    require(inventory == runtime['owned_modules_at_exit'] == read(JOB/'worker/owned-module-inventory-before-arithmetic.json'),'Before/after owned import closure')
    expected = {str(HERE/p) for p in ('e2b_attention_bmm_alignment_resume_20261008_compensated_broad.py',
        'e2b_attention_bmm_alignment_resume_20261008_capture.py','e2b_attention_bmm_alignment_resume_20261008_capture_allheads_v3.py',
        'e2b_attention_bmm_alignment_resume_20261008_operation.py','e2b_attention_bmm_alignment_resume_20261008_fp32.py',
        'e2b_attention_bmm_alignment_resume_20261008_fp32_v2.py','e2b_attention_bmm_alignment_resume_20261008_compensated.py',
        'e2b_attention_bmm_alignment_resume_20261008_compensated16.py','e2b_actor_density_v1.py','e2b_owner_snapshot_v2.py',
        'e2b_query_tiled_attention_operation_resume_20261008.py','e2b_query_tiled_attention_readout_resume_20261008.py',
        'e2b_gelu_product_backward_readout_resume_20261008.py','sft31_attention_tail_audit_v1.py','sft31_sdpa_fp64_reference_v1.py')}
    expected.update(str(ROOT/p) for p in ('benchmarks/gpu_setup/run.py','benchmarks/training_perf/gpu_queue.py'))
    require({r['path'] for r in inventory.values()} == expected and len(inventory) == 18,'All17 actual owned files/18 module names')
    for entry in inventory.values():
        require(plan['source_sha256'].get(entry['path']) == entry['sha256'] == sha(entry['path']),'Actual owned import pinned')
    require(runtime['schema'] == 'e2b_attention_bmm_alignment_broad_hybrid_operation_v1'
        and runtime['worker_sha256'] == sha(worker.__file__) and runtime['plan_sha256'] == sha(ap)
        and runtime['UUID'] == worker.UUID and runtime['physical_GPU'] == 1 and runtime['capability'] == [12,0]
        and runtime['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 1
        and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
        and runtime['Torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
        and runtime['worker_seconds'] <= 240 and runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= 11*2**30
        and runtime['peak_RSS_bytes'] <= 16*2**30 and runtime['precision_flags_restored'] is True
        and runtime['precision_flags_false_during_arithmetic_source_guarded'] is True
        and runtime['compensated_launch_configuration'] == worker.CONFIG,'Actual identity/precision/caps/configuration')
    require(len(set(runtime['inherited_leases'])) == 2 and all(n >= 3 for n in runtime['inherited_leases'])
        and all(runtime[k] is False for k in ('actual_uncaptured_heads_repeated','controlled_timing',
            'complete_attention_VJP_or_SFT_accuracy','quality_qualified','automatic_promotion')),'Lease and operation-only scope')
    cases = worker.capture_cases(plan)
    require([r['case_id'] for r in runtime['cases']] == [r['case_id'] for r in cases] and len(cases) == 18,'All18 prespecified actual cases, no exclusions')
    references,hash_cache,summary = {},{},[]
    reference_bytes,reused,new = 0,0,0
    for row,case in zip(runtime['cases'],cases):
        n,head,rank = case['input_tokens'],case['head'],case['rank']
        arm = 'hybrid_'+case['name']
        require(row['original_capture'] == case['proof'] and row['actual_head'] == head and row['actual_fixture_rank'] == rank
            and row['represented_inputs_and_incoming_from_actual_capture'] is True and row['original_A_metadata'] == case['tensors']['A']
            and row['original_B_metadata'] == case['tensors']['B'] and row['native_mm_repeat_BF16_bytes_exact_diagnostic'] is True
            and row['repeat_accuracy_reuses_identical_native_output'] is True,'Actual represented head/native strides/repeat control')
        require(set(row['timing']) == {'native_mm',arm} and set(row['screen']) == {arm},'Only prespecified actual timing arms')
        for timing in row['timing'].values():
            require(len(timing['samples_ms']) == 3 and all(math.isfinite(x) and x > 0 for x in timing['samples_ms'])
                and timing['median_ms'] == sorted(timing['samples_ms'])[1] and timing['includes_materialization_and_crop'] is True,'Allocation-inclusive medians')
        for metric in row['numerical'].values():
            metric_contract(metric,n)
        controls_exact = row['numerical']['captured_bmm_actual_head'] == row['numerical']['native_mm']
        ratio = row['timing'][arm]['median_ms']/row['timing']['native_mm']['median_ms']
        screen = row['screen'][arm]
        require(ratio == screen['ratio_to_native_mm'],'Actual median ratio')
        if ratio > plan['policy']['stop_slower_ratio']:
            require(screen == dict(status='STOPPED_CLEARLY_SLOWER',ratio_to_native_mm=ratio,numerical_gate_not_evaluated=True)
                and arm not in row['numerical'],'Slower candidate accuracy remains unevaluated')
        else:
            require(screen['status'] == 'SCREENED_AND_ASSESSED' and screen['numerical_gate'] == row['numerical'][arm]['coordinate_and_each_row_gates_pass'],'Unchanged candidate gates')
        ref = row['retained_F64_reference']
        path = JOB/'worker'/(case['case_id']+'-represented-F64-reference.npy')
        require(ref['path'] == str(path) and ref['sha256'] == sha(path) and ref['dtype'] == 'float64' and ref['shape'] == [n,512]
            and ref['actual_fixture'] == case['proof'] and ref['actual_fixture_rank'] == rank and ref['actual_head'] == head
            and ref['Torch_git'] == runtime['Torch_git'] and ref['CPU_F64_contractions'] == 0,'Exact retained F64 case binding')
        reference_header(path,n)
        for key in ('A','B'):
            require(ref['represented_'+key+'_sha256'] == payload_head_sha(case['proof']['path'],case['tensors'][key],key,head,hash_cache),'Exact retained actual operand bytes bound to reference')
        cache = plan['reusable_head0_references'].get(case['name']) if (rank,head) == (1,0) else None
        if ref['reused_prior_reference']:
            require(ref['reused_prior_reference'] == cache and ref['new_GPU_F64_contraction'] is False
                and ref['sha256'] == cache['sha256'] == sha(cache['path'])
                and all(ref[k] == cache[k] for k in ('represented_A_sha256','represented_B_sha256','Torch_git','shape','dtype')),'Exact earned reference reuse on same actual input bytes')
            reused += 1
        else:
            require(ref['new_GPU_F64_contraction'] is True,'Fresh reference generation identity')
            new += 1
        references[case['case_id']] = ref
        reference_bytes += path.stat().st_size
        summary.append({**{k:row[k] for k in ('case_id','name','actual_fixture_rank','actual_head','timing','screen','numerical')},
                        'captured_and_native_metrics_exact_diagnostic':controls_exact})
    require(new == runtime['new_GPU_F64_contractions'] <= 18 and runtime['CPU_F64_contractions'] == 0
        and reused+new == 18 and reference_bytes <= plan['policy']['F64_reference_archive_cap_bytes'] == 576*2**20,'Fixed actual reference count/archive budget')
    compiled_path = JOB/'worker/compiled-kernel-metadata.json'
    compiled,compiled_bytes = read(compiled_path),0
    require(set(compiled) == {name+'-N'+str(n) for name in worker.NAMES for n in (7437,8126)},'All four launched geometry/kernels retained')
    for name,meta in compiled.items():
        source = Path(worker.kahan.__file__) if name.startswith('forward-AV-') else Path(worker.neumaier.__file__)
        require(meta['source_path'] == str(source) and meta['source_sha256'] == plan['source_sha256'][str(source)]
            and meta['target_arch'] == 120 and meta['num_warps'] == 4 and meta['n_regs'] >= 0 and meta['n_spills'] >= 0
            and meta['shared_bytes'] >= 0 and len(meta['compiler_hash']) == 64 and set(meta['artifacts']) == {'ptx','cubin'},'Actual source-bound compiled resources')
        for kind,artifact in meta['artifacts'].items():
            path = JOB/'worker'/(name+'.'+kind)
            require(artifact['path'] == str(path) and artifact['sha256'] == sha(path) and artifact['bytes'] == path.stat().st_size > 0,'Independently rehashed retained PTX/cubin bytes')
            with path.open('rb') as stream:
                if kind == 'cubin':require(stream.read(4) == b'\x7fELF','Retained actual ELF cubin')
            compiled_bytes += artifact['bytes']
    require(compiled_bytes <= 16*2**20,'Bounded retained compiled binaries')
    rank1 = [r for r in summary if r['actual_fixture_rank'] == 1]
    all_rank1_pass = all(r['screen']['hybrid_'+r['name']].get('numerical_gate') is True for r in rank1)
    unassessed = [r['case_id'] for r in summary if 'numerical_gate_not_evaluated' in r['screen']['hybrid_'+r['name']]]
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    require(hwm <= 300*2**20 and time.monotonic()-began <= 120 and all(n not in sys.modules for n in ('torch','numpy','triton')),'Bounded stdlib CPU audit')
    result = dict(schema='e2b_attention_actual_broad_hybrid_readout_v1',
        status='ACTUAL_ALL_RANK1_HEADS_PASS_RANK5_STOPPED_SLOWER' if all_rank1_pass else 'ACTUAL_BROAD_HYBRID_NUMERICAL_FAILURE',
        actual_receipt_and_declared_archives_pass=True,actual_owned_import_closure_complete=True,owned_module_inventory=inventory,
        actual_owned_module_names=len(inventory),actual_owned_unique_files=len(expected),GPU_receipt=receipt,
        source_archive_count=len(set(manifest['source_sha256'].values())),operation_result_sha256=sha(JOB/'worker/operation-result.json'),
        protected_original_policy=plan['policy'],all18_prespecified_actual_cases_present=True,all16_rank1_head_case_gates_pass=all_rank1_pass,
        candidate_accuracy_not_evaluated_due_to_speed=unassessed,source_bound_reported_full_array_metrics=True,
        independent_full_array_recompute=False,cases=summary,retained_F64_references=references,retained_F64_reference_bytes=reference_bytes,
        reference_header_SHA_and_actual_operand_byte_binding_verified=True,exact_prior_reference_reuses=reused,new_GPU_F64_contractions=new,
        CPU_F64_contractions=0,independent_reference_array_recompute=False,compiled_kernel_metadata=compiled,
        compiled_kernel_metadata_sha256=sha(compiled_path),compiled_binary_bytes=compiled_bytes,
        binary_hash_independent_recompute=True,compiled_metadata_recorded_outside_timing=True,
        qualified_scope='First global layer4 actual rank1 N7437 all8 AV/dQ represented heads only; actual rank5 N8126 hybrid accuracy unevaluated after speed stop.',
        full_geometry_numerical_qualification=False,controlled_performance=False,complete_attention_VJP=False,training_quality_qualified=False,
        SFT_promotion=False,automatic_promotion=False,CPU_affinity=[46],peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began)
    original.write(output,result)
    print(json.dumps({k:result[k] for k in ('status','all16_rank1_head_case_gates_pass','candidate_accuracy_not_evaluated_due_to_speed',
        'retained_F64_reference_bytes','exact_prior_reference_reuses','new_GPU_F64_contractions','compiled_binary_bytes','peak_RSS_bytes','wall_seconds')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    assess(parser.parse_args().output)
