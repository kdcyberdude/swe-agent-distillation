"""Source-only grouped-M bijection, unchanged arithmetic and held G1 packet."""
import ast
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

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_probe_v1 as worker


def factory(path,name):
    raw = Path(path).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(raw,node)


def kernel_inverse(code):
    mapping = ('        pid = tl.program_id(0)\n        num_m = tl.cdiv(M, BM)\n        num_n = tl.cdiv(N, BN)\n'
        '        group_span = GROUP_M * num_n\n        first_m = (pid // group_span) * GROUP_M\n'
        '        group_size = tl.minimum(num_m - first_m, GROUP_M)\n        local = pid % group_span\n'
        '        tile_m = first_m + local % group_size\n        tile_n = local // group_size\n'
        '        rows = tile_m * BM + tl.arange(0, BM)\n        cols = tile_n * BN + tl.arange(0, BN)\n')
    old = '        rows = tl.program_id(0) * BM + tl.arange(0, BM)\n        cols = tl.program_id(1) * BN + tl.arange(0, BN)\n'
    worker.original.require(code.count(mapping) == code.count(', GROUP_M: tl.constexpr') == code.count('head = tl.program_id(1)') == 1,
        'Only composite tile order, head axis and group constexpr seams')
    return code.replace(mapping,old,1).replace(', GROUP_M: tl.constexpr','',1).replace('head = tl.program_id(1)','head = tl.program_id(2)',1)


def mapping_proof():
    records = []
    for bm in (32,64):
        nm,nn = (7437+bm-1)//bm,8
        for group in worker.GROUPS:
            seen = set()
            for pid in range(nm*nn):
                span = group*nn
                first = (pid//span)*group
                size = min(nm-first,group)
                local = pid%span
                tile = (first+local%size,local//size)
                worker.original.require(size > 0 and 0 <= tile[0] < nm and 0 <= tile[1] < nn
                    and tile not in seen,'Every actual partial-group tile unique and bounded')
                seen.add(tile)
            worker.original.require(seen == {(m,n) for m in range(nm) for n in range(nn)},'Complete Cartesian tile coverage')
            for head in range(8):
                for row,k in ((0,0),(7436,7436)):
                    worker.original.require(head*7437**2+row*7437+k == (head*7437+row)*7437+k < 8*7437**2 < 2**31,'Actual disjoint A heads and32-bit bound')
                for row,col in ((0,0),(7436,511)):
                    worker.original.require(head*0+row*512+col == row*512+col < 7437*512,'Native B zero-head-stride alias')
                    worker.original.require(head*7437*512+row*512+col == (head*7437+row)*512+col < 8*7437*512,'Distinct complete output head addresses')
            records.append(dict(block_M=bm,M_tiles=nm,N_tiles=nn,GROUP_M=group,heads=8,
                programs_per_head=nm*nn,last_group_size=nm-((nm-1)//group)*group,complete_unique_bounded_tiles=True,
                native_zero_head_stride_preserved=True,actual_head_offsets_preserved=True))
    return records


def prepare():
    began = time.monotonic()
    original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
    original.require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU46/source-only/math1/emptyCUDA')
    prefix = 'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-grouped-'
    cpu_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_CPU_resume_20261008_v1'
    cpu_result,cpu_receipt = cpu_job/'worker/readout-result.json',cpu_job/'receipt.json'
    original.require(original.sha(cpu_result) == '32fa12a680ce4a0c8bc6f8fbe4edb6d0f3b284e25830598eecfd5fa31d26ff06','Actual independentCPU all16 result')
    audit,receipt = original.read(cpu_result),original.read(cpu_receipt)
    original.require(receipt['exit_code'] == 0 and receipt['timed_out'] is False and receipt['reason'] == 'completed'
        and audit['all16_actual_head_case_gates_pass'] is True and audit['independent_full_array_recompute'] is True,'Earned actual candidate qualification')
    old_plan_path = HERE/'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-admitted-plan-v1.json'
    old_plan = original.read(old_plan_path)
    original.require(original.sha(old_plan_path) == 'bf409bd8c2e7d0df16eb6f63dcedc59355f62c42440f336d35b778007f6d1b27','Frozen original batch admission')
    pins = {p:h for p,h in old_plan['source_sha256'].items() if not p.endswith('.npy')}
    golden = {row['name']:row['retained_BF16_outputs'] for row in audit['cases']}
    for records in golden.values():
        for record in records.values():pins[record['path']] = record['sha256']
    gpu_result = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_resume_20261008_gpu1_v1/worker/operation-result.json'
    original.require(original.sha(gpu_result) == audit['operation_result_sha256'] == 'b5d26bd9077e6bd1b7d0cb046d309f061cf15947f303d773a58e6176071e8256','Actual original batch result')
    readout = HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_readout_v1.py'
    executable = ROOT/'benchmarks/.venv/bin/python'
    for path in (Path(worker.__file__),Path(worker.kernels.__file__),Path(__file__).resolve(),readout,cpu_result,cpu_receipt,gpu_result,old_plan_path,executable):
        pins[str(path)] = original.sha(path)
    arithmetic = {}
    for name in ('kahan_kernel','neumaier_kernel'):
        old,new = factory(worker.prior.kernels.__file__,name),factory(worker.kernels.__file__,name)
        original.require(kernel_inverse(new) == old,'Exact unchanged original inner compensation/load/dot/store source')
        arithmetic[name] = dict(exact_inverse=True,arithmetic_changes=0,
            frozen_factory_sha256=hashlib.sha256(old.encode()).hexdigest(),grouped_factory_sha256=hashlib.sha256(new.encode()).hexdigest(),
            frozen_source_path=str(Path(worker.prior.kernels.__file__)),frozen_source_sha256=original.sha(worker.prior.kernels.__file__))
    mapping = mapping_proof()
    code = worker.source()
    original.require(worker.inverse(code) == worker.prior.source()
        and worker.prior.inverse(worker.inverse(code)) == worker.prior.prior.original_run_source(),'Exact original operation envelope inverse')
    for path in (Path(worker.__file__),Path(worker.kernels.__file__),readout):compile(path.read_text(),str(path),'exec')
    compile(code,str(worker.__file__)+':generated','exec')
    original.require('reference_heads(' not in code and 'summarize_heads(' not in code and '.double()' not in code
        and 'golden,golden_bindings = golden_outputs(case,plan)' in code and 'regression[arm] = exact_bytes(' in code
        and code.index('owned_modules = guard_owned_modules(plan)') < code.index('torch.cuda.set_per_process_memory_fraction')
        and "value[0].copy_(stored[key])" in code,'Actual represented zero-stride/exact-byte/no F64 positive source seams')
    ncu = shutil.which('ncu')
    archive_bytes = sum(Path(p).stat().st_size for p in pins)
    original.require(archive_bytes < 3*2**30,'Source archive prospective disk/transient cost bound')
    own = worker.prior.prior.capture.guard_owned_modules(dict(source_sha256=pins))
    expected_owned = {record['path'] for record in own.values()}-{str(Path(__file__).resolve())}
    expected_owned.update(str(HERE/p) for p in ('e2b_actor_density_v1.py','e2b_owner_snapshot_v2.py'))
    expected_owned.update(str(ROOT/p) for p in ('benchmarks/gpu_setup/run.py','benchmarks/training_perf/gpu_queue.py'))
    prep = dict(schema='e2b_attention_actual_grouped_batch_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root source/live-owner/shared-resource admission; grouped visit-order diagnostic after controlled all6 comparison',
        physical_GPU=1,UUID=worker.UUID,CPU_threads=1,host_RAM_GiB=16,GPU_added_cap_MiB=12288,allocator_GiB=11,
        worker_seconds=120,queue_seconds=150,worker=str(Path(worker.__file__)),worker_sha256=original.sha(worker.__file__),
        policy=json.loads(json.dumps(worker.POLICY)),source_sha256=pins,source_fork_sha256=hashlib.sha256(code.encode()).hexdigest(),
        capture_audit=old_plan['capture_audit'],prior_independent_CPU_audit=dict(path=str(cpu_result),sha256=original.sha(cpu_result)),
        prior_independent_CPU_receipt=dict(path=str(cpu_receipt),sha256=original.sha(cpu_receipt)),
        prior_actual_GPU_result=dict(path=str(gpu_result),sha256=original.sha(gpu_result)),golden_outputs=golden,
        arithmetic_inverse_proof=arithmetic,tile_mapping_proof=mapping,expected_runtime_owned_files=sorted(expected_owned),
        actual_heads=list(range(8)),actual_fixture_rank=1,input_tokens=7437,expected_operation_names=list(worker.CONFIG),
        GPU_F64_contractions=0,CPU_F64_contractions=0,F64_array_reads=0,new_BF16_output_archives=0,
        decision='Measure native all8 BMM, original head-grid batch and grouped-M1/4/8 composite tile visit orders on identical captured AV/dQ operands; every arm compares all8 BF16 output bytes with independently qualified saved outputs. Preserve frozen Kahan128/Neumaier64-w4 math and reject any byte-changing candidate.',
        hypothesis='M-fast old grid may reread the110617938-byte A head across8 output column tiles; grouped adjacent row/column tiles may improve cache reuse. Actual L2 capacity is unknown until existing device properties report it. No cache/bandwidth ceiling claim.',
        precision_semantics='Unchanged represented BF16 A/B and incoming-gradient provenance, native B head stride0, same inner dot/compensation, BF16 output. Exact output inheritance preserves each original1.5ULP+1e-6RMS/.0045row/exact-zero0 gate; no fresh numerical tolerance or recomputation.',
        timing_semantics='Warmup1/repeats3 events time complete output allocation/native or one candidate launch; >1.10 native stops further performance work. One cheap exact saved-output comparison of every arm is outside timing, even slower arms. No sequential head control or new head tuning.',
        retention=dict(compiled_artifact_cap_bytes=16*2**20,compiled_kernel_pairs=8,new_output_arrays=0,new_F64_arrays=0,
            reused_BF16_output_bytes=sum(Path(r['path']).stat().st_size for rs in golden.values() for r in rs.values())),
        source_archive_budget=dict(prospective_bytes=archive_bytes,cap_bytes=3*2**30,transient_host_cap_bytes=3*2**30,
            heavy_payloads_not_rescanned_during_source_prep=True,root_archive_cost_receipt_required=True),
        profiling=dict(ncu_source_detected_path=ncu,ncu_resolved_path=str(Path(ncu).resolve()) if ncu else None,
            invoked=False,counters_collected=False,deferred_until_timing_decision=True),
        inherited_prior_sequential_control_JIT_coverage_unestablished=True,
        CPU_readout=dict(worker=str(readout),worker_sha256=original.sha(readout),executable=dict(path=str(executable),sha256=original.sha(executable)),
            CPU_threads=1,math_threads=1,RSS_cap_bytes=300*2**20,AS_cap_bytes=2**30,inner_seconds=120,outer_seconds=150,
            CUDA_VISIBLE_DEVICES='',strategy='Stdlib streaming source/archive/golden SHA and typed exact-byte/all8 counts; no NumPy/Torch/F64 reads or reference GEMMs.'),
        complete_attention_VJP=False,full_geometry_qualification=False,training_quality_qualified=False,automatic_promotion=False,
        dispatch_dependency='Root leased G1/1CPU/16GiB host after controlled all6 pair; cannot coexist with both208GiB GRPO allocations.',
        source_preparation_fixture_or_reference_scans=False)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    worker.prior.plan_contract(prep,admitted)
    for field in ('actual_heads','worker_seconds','policy'):
        bad = copy.deepcopy(admitted)
        if field == 'actual_heads':bad[field].pop()
        elif field == 'worker_seconds':bad[field] += 1
        else:bad[field]['exact_BF16_output_mismatch_budget'] = 1
        try:worker.prior.plan_contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Protected grouped contract accepted: '+field)
    inert = subprocess.run([str(executable),str(worker.__file__)],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0)
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Pinned inert venv CLI and framework-free source proof')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Source preparation cost cap')
    proof_path = HERE/(prefix+'CPU-proof-v1.json')
    original.write(proof_path,dict(status='HELD_GROUPED8_SOURCE_AND_MAPPING_PASS_GPU_PENDING',CPU_affinity=[46],math_threads=1,
        CUDA_VISIBLE_DEVICES='',peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,default_CLI_inert=True,
        framework_imports=False,fixture_or_golden_bytes_rescanned=False,arithmetic_inverse_proof=arithmetic,
        tile_mapping_proof=mapping,exact_original_operation_envelope_inverse=True,protected_heads_time_exact_budget_rejections=True,
        source_only_owned_inventory=own,actual_GPU_evaluation=False))
    prep['CPU_source_proof'] = dict(path=str(proof_path),sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP,prep)
    manifest = original.read(HERE/'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-manifest-preparation-v1.json')
    manifest.update(label='e2b_attention_bmm_alignment_actual_batch_grouped_resume_20261008_gpu1_v1',
        command=[str(executable),str(Path(worker.__file__)),'--run','--plan',str(HERE/(prefix+'admitted-plan-v1.json')),'--output','{output}'],
        timeout_seconds=150,decision=prep['decision'],hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(worker.PREP):original.sha(worker.PREP)})
    mf = HERE/(prefix+'manifest-preparation-v1.json')
    original.write(mf,manifest)
    print(json.dumps(dict(worker_sha256=original.sha(worker.__file__),kernel_sha256=original.sha(worker.kernels.__file__),
        preparation_sha256=original.sha(worker.PREP),manifest_sha256=original.sha(mf),proof_sha256=original.sha(proof_path),
        source_pins=len(prep['source_sha256']),peak_RSS_bytes=hwm,archive_bytes=archive_bytes)))


if __name__ == '__main__':prepare()
