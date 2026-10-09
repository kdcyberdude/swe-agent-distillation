"""Source-only held four-launch counter packet; no profiler/GPU invocation."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_ncu_v1 as worker


def prepare():
    began = time.monotonic()
    original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
    original.require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One source-only CPU/math1/emptyCUDA')
    cpu_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_grouped_CPU_resume_20261008_v1'
    audit_path,receipt_path = cpu_job/'worker/readout-result.json',cpu_job/'receipt.json'
    audit,receipt = original.read(audit_path),original.read(receipt_path)
    original.require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
        and audit['status'] == 'ACTUAL_GROUPED8_SOURCE_AND_BYTE_AUDIT_PASS'
        and audit['all_declared_arms_byte_regressed'] is True,'Actual successful CPU source/byte closure before profiling preparation')
    gpu_ap = HERE/(worker.base.PREP.name.replace('preparation-v1','admitted-plan-v1'))
    gpu_mf = HERE/(worker.base.PREP.name.replace('preparation-v1','manifest-v1'))
    original.require(original.sha(gpu_ap) == '03237444b9ff09f46ab5231bfd43d5f90aca4679d5d2a06bead78df48319debd'
        and original.sha(gpu_mf) == '8d75006c70b84f5ce4a3158ffb5c23c00464c14d8e05d01a6d77b57b803c6834','Exact actual grouped GPU admission')
    gpu_plan,gpu_manifest = original.read(gpu_ap),original.read(gpu_mf)
    pins = {p:h for p,h in gpu_manifest['source_sha256'].items() if not p.endswith('.npy')}
    executable = ROOT/'benchmarks/.venv/bin/python'
    readout = HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_ncu_readout_v1.py'
    for path in (gpu_ap,gpu_mf,audit_path,receipt_path,Path(worker.__file__),Path(__file__).resolve(),readout,executable):
        pins[str(path)] = original.sha(path)
    ncu = shutil.which('ncu')
    original.require(ncu and Path(ncu).is_file() and Path(ncu).stat().st_size <= 64*2**20,'Installed bounded external ncu executable')
    tool = dict(path=ncu,resolved_path=str(Path(ncu).resolve()),sha256=original.sha(ncu),bytes=Path(ncu).stat().st_size,
        outside_project_source_archive=True,vendor_injected_libraries_not_archived=True)
    code = worker.source()
    original.require(worker.inverse(code) == worker.base.source()
        and worker.base.inverse(worker.inverse(code)) == worker.base.prior.source(),'Exact frozen operation envelope inverse')
    original.require(code.count('profiler.start()') == code.count('profiler.stop()') == 1
        and 'golden_outputs(' not in code and 'exact_bytes(' not in code and '.double()' not in code
        and 'torch.cuda.synchronize()\n                del warm\n' in code
        and "selected_M = 8 if case['name'] == 'forward-AV' else 1" in code
        and code.index('owned_modules = guard_owned_modules(plan)') < code.index('torch.cuda.set_per_process_memory_fraction'),
        'Only four warmed targeted profile ranges; no reference or numerical work')
    for path in (Path(worker.__file__),readout):compile(path.read_text(),str(path),'exec')
    compile(code,str(worker.__file__)+':generated','exec')
    inventory = worker.base.prior.prior.capture.guard_owned_modules(dict(source_sha256=pins))
    archive_bytes = sum(Path(p).stat().st_size for p in pins)
    original.require(archive_bytes <= 3*2**30,'Prospective retained source/input archive bound')
    prep = dict(schema='e2b_attention_grouped_four_launch_ncu_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root G1/source/shared-host admission after actual grouped CPU audit; counters diagnostic only',
        worker=str(Path(worker.__file__)),worker_sha256=original.sha(worker.__file__),source_sha256=pins,
        source_fork_sha256=hashlib.sha256(code.encode()).hexdigest(),executable=dict(path=str(executable),sha256=original.sha(executable)),
        capture_audit=gpu_plan['capture_audit'],prior_actual_CPU_audit=dict(path=str(audit_path),sha256=original.sha(audit_path)),
        prior_actual_CPU_receipt=dict(path=str(receipt_path),sha256=original.sha(receipt_path)),external_ncu=tool,
        physical_GPU=1,UUID=worker.UUID,CPU_threads=1,host_RAM_GiB=16,GPU_added_cap_MiB=12288,allocator_GiB=11,
        worker_seconds=120,queue_seconds=150,profiler_subprocess_seconds=110,profiled_launches=4,warmups_per_arm=1,
        metrics=list(worker.METRICS),replay_mode='kernel',cache_control='all',clock_control='none',profile_from_start=False,
        actual_cases=[dict(name='forward-AV',arms=['old_batch_control','grouped_M8']),
                      dict(name='backward-QK-1',arms=['old_batch_control','grouped_M1'])],
        policy=json.loads(json.dumps(worker.base.POLICY)),arithmetic_inverse_proof=gpu_plan['arithmetic_inverse_proof'],
        tile_mapping_proof=gpu_plan['tile_mapping_proof'],actual_heads=list(range(8)),input_tokens=7437,actual_fixture_rank=1,
        decision='Measure read/write DRAM bytes, L2 read sectors/hit rate, SM throughput and active-warps on four unchanged actual8-head kernels. Determine whether grouped visit order reduces repeated loads and what resource may limit dQ; no new arithmetic, BF16 output dump, FP64 reference or numerical gate check.',
        profiling_semantics='One warmed launch per arm inside CUDA profiler start/stop; kernel replay resets cache for reproducible cold-cache counter comparisons. Explicit clock-control none. Multipass profiling overhead/cold cache distinguish these counters from ordinary warmed three-repeat timings and whole training performance.',
        ownership_semantics='Outer queue worker holds original inherited G1 lease descriptors and forwards both descriptors through ncu to the child; original child verifies inherited leases and live owners/caps. Failure to preserve descriptors stops before arithmetic.',
        retained_profile_artifact_cap_bytes=64*2**20,compiled_kernel_pairs=4,compiled_binary_cap_bytes=16*2**20,
        source_archive_budget=dict(prospective_bytes=archive_bytes,cap_bytes=3*2**30,transient_host_cap_bytes=3*2**30,root_archive_cost_receipt_required=True),
        GPU_F64_contractions=0,CPU_F64_contractions=0,F64_array_reads=0,new_numerical_checks=False,
        no_permission_bypass_or_automatic_metric_retry=True,unsupported_counter_or_permission_failure_retained=True,
        NVIDIA_primary_CLI_reference='https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html',
        L2_capacity='Use recorded device property or raw profiler device attribute only; unavailable remains unknown.',
        CPU_readout=dict(worker=str(readout),worker_sha256=original.sha(readout),CPU_threads=1,math_threads=1,
            RSS_cap_bytes=300*2**20,AS_cap_bytes=2**30,inner_seconds=120,outer_seconds=150,CUDA_VISIBLE_DEVICES=''),
        complete_attention_VJP=False,full_geometry_qualification=False,training_quality_qualified=False,automatic_promotion=False)
    original.require([row['name'] for row in audit['cases']] == list(worker.base.CONFIG)
        and all(row['exact_output_regression']['old_batch_control']['exact_BF16_bytes'] is True
            and row['exact_output_regression']['grouped_M8' if row['name'] == 'forward-AV' else 'grouped_M1']['exact_BF16_bytes'] is True
            for row in audit['cases']),'Both selected actual qualified four arms; JSON-only source preparation')
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    worker.plan_contract(prep,admitted)
    for field in ('profiled_launches','cache_control','metrics'):
        bad = copy.deepcopy(admitted)
        if field == 'profiled_launches':bad[field] += 1
        elif field == 'cache_control':bad[field] = 'none'
        else:bad[field].pop()
        try:worker.plan_contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Protected profile change accepted: '+field)
    inert = subprocess.run([str(executable),str(worker.__file__)],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0)
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Pinned inert profile CLI and source-only proof')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Bounded source preparation')
    proof_path = HERE/(worker.PREFIX+'CPU-source-proof-v1.json')
    original.write(proof_path,dict(status='HELD_FOUR_LAUNCH_NCU_SOURCE_PASS',CPU_affinity=sorted(os.sched_getaffinity(0)),
        peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,math_threads=1,CUDA_VISIBLE_DEVICES='',
        framework_imports=False,ncu_invoked=False,GPU_calls=0,fixture_or_golden_scans=False,
        exact_original_operation_inverse=True,four_targeted_start_stop_source_ranges=True,owned_inventory=inventory,
        protected_launch_count_cache_metrics_rejections=True))
    prep['CPU_source_proof'] = dict(path=str(proof_path),sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP,prep)
    manifest = dict(gpu_manifest)
    manifest.update(label='e2b_attention_bmm_alignment_actual_batch_grouped_ncu_resume_20261008_gpu1_v1',
        command=[str(executable),str(Path(worker.__file__)),'--run','--plan',str(HERE/(worker.PREFIX+'admitted-plan-v1.json')),'--output','{output}'],
        decision=prep['decision'],default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(worker.PREP):original.sha(worker.PREP)})
    mf = HERE/(worker.PREFIX+'manifest-preparation-v1.json')
    original.write(mf,manifest)
    print(json.dumps(dict(preparation_sha256=original.sha(worker.PREP),manifest_sha256=original.sha(mf),
        worker_sha256=original.sha(worker.__file__),proof_sha256=original.sha(proof_path),source_pins=len(prep['source_sha256']),
        peak_RSS_bytes=hwm,archive_bytes=archive_bytes,external_ncu=tool)))


if __name__ == '__main__':prepare()
