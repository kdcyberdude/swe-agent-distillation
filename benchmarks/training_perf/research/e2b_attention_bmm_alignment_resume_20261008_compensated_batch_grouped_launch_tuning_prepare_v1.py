"""Source-only held six dQ launch configurations with actual saved controls."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_launch_tuning_probe_v1 as worker


def prepare():
    began = time.monotonic()
    original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
    original.require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU46/source-only/math1/emptyCUDA')
    old = original.read(worker.base.PREP)
    cpu_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_grouped_CPU_resume_20261008_v1'
    audit_path,receipt_path = cpu_job/'worker/readout-result.json',cpu_job/'receipt.json'
    original.require(original.sha(audit_path) == 'ceab1b11665f8b17eef4d508a88498d1424174055c7c90cab1f8c7003a1356bd','Actual independently audited grouped source/byte milestone')
    audit,receipt = original.read(audit_path),original.read(receipt_path)
    original.require(receipt['exit_code'] == 0 and receipt['timed_out'] is False and audit['status'] == 'ACTUAL_GROUPED8_SOURCE_AND_BYTE_AUDIT_PASS','Actual successful strict grouped milestone')
    row = next(r for r in audit['cases'] if r['name'] == 'backward-QK-1')
    meta = audit['compiled_kernel_metadata']['grouped-M1-backward-QK-1']
    original.require(row['exact_output_regression']['grouped_M1']['exact_BF16_bytes'] is True
        and meta['n_regs'] == 168 and meta['n_spills'] == 0 and meta['shared_bytes'] == 8192
        and meta['source_sha256'] == original.sha(worker.base.kernels.__file__), 'Actual qualified unchanged M1 source and compiled resources')
    readout = HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_launch_tuning_readout_v1.py'
    executable = ROOT/'benchmarks/.venv/bin/python'
    seed = dict(old['source_sha256'])
    for path in (Path(worker.__file__),Path(__file__).resolve(),readout):seed[str(path)] = original.sha(path)
    own = worker.base.prior.prior.capture.guard_owned_modules(dict(source_sha256=seed))
    required = {r['path'] for r in own.values()}
    required.update(str(HERE/p) for p in ('e2b_actor_density_v1.py','e2b_owner_snapshot_v2.py'))
    required.update(str(ROOT/p) for p in ('benchmarks/gpu_setup/run.py','benchmarks/training_perf/gpu_queue.py'))
    pins = {p:seed[p] for p in required}
    # Previous archived capture/CPU qualifications remain earned evidence; current executable import closure is pinned directly.
    golden = {'backward-QK-1':old['golden_outputs']['backward-QK-1']}
    for record in golden['backward-QK-1'].values():pins[record['path']] = record['sha256']
    for key in ('capture_audit','prior_independent_CPU_audit','prior_actual_GPU_result'):
        link = old[key]
        pins[link['path']] = link['sha256']
    capture = original.read(old['capture_audit']['path'])
    case = next(c for c in capture['operations'] if c['name'] == 'backward-QK-1')
    pins[case['proof']['path']] = case['proof']['sha256']
    for path in (audit_path,receipt_path,readout,
                 HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_readout_v1.py'):
        pins[str(path)] = original.sha(path)
    # Avoid reading vendor executable bytes during the controlled training pair; replay checks this earned pin before arithmetic.
    executable_sha = old['CPU_readout']['executable']['sha256']
    original.require(old['CPU_readout']['executable']['path'] == str(executable),'Same previously pinned executable')
    pins[str(executable)] = executable_sha
    for p,h in old['source_sha256'].items():
        if '/numpy-' in p and p.endswith('/METADATA') or '/numpy/' in p and (p.endswith('__init__.py') or '_multiarray_umath.' in p):pins[p] = h
    code = worker.source()
    original.require(worker.inverse(code) == worker.base.source()
        and worker.base.inverse(worker.inverse(code)) == worker.base.prior.source(),'Exact original operation envelope inverse')
    for path in (Path(worker.__file__),readout):compile(path.read_text(),str(path),'exec')
    compile(code,str(worker.__file__)+':generated','exec')
    physical = Path(worker.base.kernels.__file__)
    original.require(original.sha(physical) == 'f2a39fa3fc8deb72a0b816bec029098d3f949870148aa1b429b05712a43a6e39'
        and '64,64,16,32,1,1,num_warps=warps,num_stages=stages,enable_fp_fusion=False' in Path(worker.__file__).read_text()
        and worker.VARIANTS == ((4,1),(4,2),(4,3),(8,1),(8,2),(8,3)), 'Frozen M1 Neumaier source and only six warp/stage launch choices')
    original.require('reference_heads(' not in code and '.double()' not in code
        and 'regression[arm] = exact_bytes(value' in code and "retain_provisional(value,case,arm,output)" in code
        and code.index('owned_modules = guard_owned_modules(plan)') < code.index('torch.cuda.set_per_process_memory_fraction'),
        'Actual saved all8 byte comparisons, promising output retention, zero new reference math')
    expected_owned = required-{str(Path(__file__).resolve())}
    archive_bytes = sum(Path(p).stat().st_size for p in pins)
    original.require(archive_bytes <= 2*2**30,'Prospective minimal executable/dQ input archive bound')
    prep = dict(schema='e2b_attention_dQ_launch_tuning_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root admission after controlled all6 SFT pair; launch-only operation screen, counters unavailable',
        worker=str(Path(worker.__file__)),worker_sha256=original.sha(worker.__file__),source_sha256=pins,
        source_fork_sha256=hashlib.sha256(code.encode()).hexdigest(),policy=json.loads(json.dumps(worker.POLICY)),
        capture_audit=old['capture_audit'],prior_independent_CPU_audit=old['prior_independent_CPU_audit'],
        prior_actual_GPU_result=old['prior_actual_GPU_result'],golden_outputs=golden,
        prior_grouped_CPU_audit=dict(path=str(audit_path),sha256=original.sha(audit_path)),
        prior_grouped_CPU_receipt=dict(path=str(receipt_path),sha256=original.sha(receipt_path)),
        expected_runtime_owned_files=sorted(expected_owned),arithmetic_inverse_proof=old['arithmetic_inverse_proof']['neumaier_kernel'],
        tile_mapping_proof=[r for r in old['tile_mapping_proof'] if r['block_M'] == 64 and r['GROUP_M'] == 1],
        actual_fixture_rank=1,input_tokens=7437,actual_heads=list(range(8)),operation_names=['backward-QK-1'],
        frozen_kernel=dict(block_M=64,block_N=64,block_K=16,chunk_K=32,mode=1,GROUP_M=1,enable_fp_fusion=False,
            source_path=str(physical),source_sha256=original.sha(physical)),launch_variants=[list(v) for v in worker.VARIANTS],
        qualified_control=dict(num_warps=4,num_stages=2,compiled_resources=meta,
            measured_median_ms=row['timing']['grouped_M1']['median_ms'],native_median_ms=row['timing']['native_bmm']['median_ms']),
        hypothesis='Qualified dQ M1 has168 registers/thread,0 spills and8192B shared, but remains~3.4% slower than native. Eight warps and pipeline stages1/2/3 may change register allocation, latency hiding and occupancy. Active occupancy and the bottleneck are unmeasured; counter permission failed.',
        decision='Find a faster actual8-head dQ launch while preserving frozen Neumaier partialK32/BK16 source. Compare all6 variant bytes with qualified saved outputs. Exact matches inherit prior gates; faster byte-changing variants remain provisional and retain outputs for unchanged saved F64 head references in a later bounded CPU check.',
        timing_semantics='Native and qualified M1 warm1/repeat3 controls include complete output allocation. Warps4/stages2 aliases the control timing; other5 arms each warm1/repeat3. >1.10 of best seen/native stops further performance work. One cheap exact byte comparison of every arm is outside timing; no new FP64 quality campaign.',
        precision_semantics='Original represented BF16 A/B and native incoming-gradient provenance, zero head stride B, same physical inner load/dot/Neumaier/store source. Compiler launch changes may alter FP32 dot lowering. Byte changes alone do not disqualify; original1.5BF16ULP+1e-6each-headRMS/.0045eachrow/exactzero0 gates remain unchanged for later reference assessment.',
        provisional_retention=dict(cap_bytes=512*2**20,maximum_variant_payload_bytes=6*2*8*7437*512,
            criterion='Only byte-changing variants with median faster than BOTH native and qualified M1 controls; actual all8 BF16 bits and original fixture binding, outside timing.'),
        new_GPU_F64_contractions=0,CPU_F64_contractions=0,F64_array_reads=0,new_reference_arrays=0,
        physical_GPU=1,UUID=worker.UUID,CPU_threads=1,host_RAM_GiB=16,GPU_added_cap_MiB=12288,allocator_GiB=11,
        worker_seconds=120,queue_seconds=150,compiled_kernel_pairs=6,compiled_binary_cap_bytes=16*2**20,
        source_archive_budget=dict(prospective_bytes=archive_bytes,cap_bytes=2*2**30,root_archive_cost_receipt_required=True),
        CPU_readout=dict(worker=str(readout),worker_sha256=original.sha(readout),executable=dict(path=str(executable),sha256=executable_sha),
            CPU_threads=1,math_threads=1,RSS_cap_bytes=300*2**20,AS_cap_bytes=2**30,inner_seconds=120,outer_seconds=150,CUDA_VISIBLE_DEVICES=''),
        counters_unavailable_due_to_ERR_NVGPUCTRPERM=True,no_profiler_retry_or_permission_change=True,
        active_occupancy_measured=False,full_geometry_qualification=False,complete_attention_VJP=False,training_quality_qualified=False,automatic_promotion=False,
        source_preparation_payload_scans=False)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    worker.base.prior.plan_contract(prep,admitted)
    for field in ('launch_variants','frozen_kernel','worker_seconds','policy'):
        bad = copy.deepcopy(admitted)
        if field == 'launch_variants':bad[field].pop()
        elif field == 'frozen_kernel':bad[field]['chunk_K'] = 16
        elif field == 'worker_seconds':bad[field] += 1
        else:bad[field]['each_row_RMSE_over_reference_row_RMS'] = .005
        try:worker.base.prior.plan_contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Protected launch/mathematical contract accepted: '+field)
    inert = subprocess.run([str(executable),str(Path(worker.__file__))],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0)
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Pinned inert CLI and source-only proof')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Bounded source-only preparation')
    proof_path = HERE/(worker.PREFIX+'CPU-source-proof-v1.json')
    original.write(proof_path,dict(status='HELD_DQ_SIX_LAUNCH_SOURCE_PASS',CPU_affinity=[46],math_threads=1,CUDA_VISIBLE_DEVICES='',
        peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,framework_imports=False,fixture_golden_or_reference_scans=False,
        exact_original_envelope_inverse=True,frozen_physical_kernel_source=True,only_warps_and_stages_changed=True,
        faster_byte_changes_retained_provisionally=True,protected_launch_chunk_time_row_gate_rejections=True,source_only_owned_inventory=own))
    prep['CPU_source_proof'] = dict(path=str(proof_path),sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP,prep)
    manifest = original.read(HERE/'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-grouped-manifest-preparation-v1.json')
    manifest.update(label='e2b_attention_bmm_alignment_actual_dQ_launch_tuning_resume_20261008_gpu1_v1',
        command=[str(executable),str(Path(worker.__file__)),'--run','--plan',str(HERE/(worker.PREFIX+'admitted-plan-v1.json')),'--output','{output}'],
        decision=prep['decision'],hold_reason=prep['hold_reason'],source_sha256={**prep['source_sha256'],str(worker.PREP):original.sha(worker.PREP)})
    mf = HERE/(worker.PREFIX+'manifest-preparation-v1.json')
    original.write(mf,manifest)
    print(json.dumps(dict(preparation_sha256=original.sha(worker.PREP),manifest_sha256=original.sha(mf),
        worker_sha256=original.sha(worker.__file__),proof_sha256=original.sha(proof_path),source_pins=len(prep['source_sha256']),
        peak_RSS_bytes=hwm,archive_bytes=archive_bytes)))


if __name__ == '__main__':prepare()
