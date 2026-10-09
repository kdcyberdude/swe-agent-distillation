"""Bounded source-only held actual8-head packet and exact kernel arithmetic inverses."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_probe_v1 as worker


def function_source(path,name):
    raw = Path(path).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(raw,node)


def kernel_inverse(code,name,cache):
    signature = '                    ASH: tl.constexpr, BSH: tl.constexpr, YSH: tl.constexpr,\n'
    offsets = '        head = tl.program_id(2)\n        A = A + head * ASH\n        B = B + head * BSH\n        Y = Y + head * YSH\n'
    worker.original.require(code.count(signature) == code.count(offsets) == 1 and code.count(cache) == 5,'Only actual-head pointer and cache-name seams')
    code = code.replace(signature,'',1).replace(offsets,'',1).replace(cache,'_KERNEL')
    return code.replace('def '+name+'():','def kernel():',1)


def prepare():
    began = time.monotonic()
    original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
    original.require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU46/source-only/math1/emptyCUDA')
    prefix = 'e2b-attention-bmm-alignment-resume-20261008-'
    audit_path = HERE/(prefix+'compensated-broad-readout-result-v1.json')
    decision_path = HERE/(prefix+'compensated-broad-next-decision-v1.json')
    original.require(original.sha(audit_path) == 'af566c7e439bf3d43afff5c2dd84c199c28d87ff9b395e6eebdecf29df842f37'
        and original.sha(decision_path) == '2511aee7bd59f9e8b63b669c36a83c95c82ec78e347c17ffe24a4d4d32867f49','Actual prior audit/next decision immutable')
    audit = original.read(audit_path)
    original.require(audit['all16_rank1_head_case_gates_pass'] is True and audit['reference_header_SHA_and_actual_operand_byte_binding_verified'] is True,
        'Earned unchanged all8-head arithmetic/reference inputs')
    broad_prep = original.read(worker.prior.PREP)
    pins = {p:h for p,h in broad_prep['source_sha256'].items()
        if 'jobs/e2b_attention_bmm_alignment_actual_geometry_rank5_resume_' not in p
        and not p.endswith('-represented-F64-reference.npy')}
    refs = {name:{str(head):audit['retained_F64_references']['rank1-head'+str(head)+'-'+name] for head in range(8)} for name in worker.prior.NAMES}
    for records in refs.values():
        for ref in records.values():pins[ref['path']] = ref['sha256']
    readout = HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_batch_readout_v1.py'
    executable = ROOT/'benchmarks/.venv/bin/python'
    site = ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
    metadata = next(site.glob('numpy-*.dist-info/METADATA'))
    version = next(line[9:] for line in metadata.read_text().splitlines() if line.startswith('Version: '))
    original.require(version == '2.3.5','Pinned existing NumPy reader version')
    new_sources = [Path(worker.__file__),Path(worker.kernels.__file__),Path(__file__).resolve(),readout,audit_path,decision_path,
        HERE/'e2b_attention_bmm_alignment_resume_20261008_compensated_broad_readout.py',
        HERE/(prefix+'compensated-broad-readout-CPU-receipt-v2.json'),executable,metadata,site/'numpy/__init__.py',
        next((site/'numpy/_core').glob('_multiarray_umath*.so'))]
    for path in new_sources:pins[str(path)] = original.sha(path)
    kernel_proof = {}
    for name,cache,old_module in (('kahan_kernel','_KAHAN_KERNEL',worker.prior.kahan),('neumaier_kernel','_NEUMAIER_KERNEL',worker.prior.neumaier)):
        code = function_source(worker.kernels.__file__,name)
        old = function_source(old_module.__file__,'kernel')
        original.require(kernel_inverse(code,name,cache) == old,'Byte-identical original inner dot/compensation/source inverse')
        kernel_proof[name] = dict(frozen_source_path=str(Path(old_module.__file__)),frozen_source_sha256=original.sha(old_module.__file__),
            original_factory_sha256=hashlib.sha256(old.encode()).hexdigest(),head_grid_factory_sha256=hashlib.sha256(code.encode()).hexdigest(),
            exact_inverse=True,arithmetic_changes=0)
    for head in range(8):
        for row,k in ((0,0),(7436,7436)):
            original.require(head*7437**2+row*7437+k == (head*7437+row)*7437+k < 8*7437**2 < 2**31,'Actual A head address and32-bit index bound')
        for row,col in ((0,0),(7436,511)):
            original.require(head*0+row*512+col == row*512+col < 7437*512,'Original B native broadcast address')
            original.require(head*7437*512+row*512+col == (head*7437+row)*512+col < 8*7437*512,'Distinct actual output head address')
    code = worker.source()
    original.require(worker.inverse(code) == worker.prior.original_run_source(),'Exact original operation envelope inverse')
    for path in (Path(worker.__file__),Path(worker.kernels.__file__),readout):compile(path.read_text(),str(path),'exec')
    compile(code,str(worker.__file__)+':generated','exec')
    original.require(code.index('owned_modules = guard_owned_modules(plan)') < code.index('torch.cuda.set_per_process_memory_fraction')
        and 'torch.mm(a.double()' not in code and 'return torch.bmm(a, b)' in code
        and 'value[0].copy_(stored[key])' in code and 'retained_outputs = retain_outputs' in code,'Positive native8/zero-stride/reuse/output-retention source seams')
    prep = dict(schema='e2b_attention_actual_batch_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root source/live-owner/shared-host admission required; actual rank1 layer4 operation scope only',
        physical_GPU=1,UUID=worker.UUID,CPU_threads=1,host_RAM_GiB=16,GPU_added_cap_MiB=12288,allocator_GiB=11,
        worker_seconds=120,queue_seconds=150,worker=str(Path(worker.__file__)),worker_sha256=original.sha(worker.__file__),
        policy=json.loads(json.dumps(worker.POLICY)),source_sha256=pins,source_fork_sha256=hashlib.sha256(code.encode()).hexdigest(),
        capture_audit=broad_prep['successful_capture_evidence']['1'],prior_operation_audit=dict(path=str(audit_path),sha256=original.sha(audit_path)),
        next_decision=dict(path=str(decision_path),sha256=original.sha(decision_path)),references=refs,
        arithmetic_inverse_proof=kernel_proof,expected_operation_names=list(worker.prior.NAMES),actual_fixture_rank=1,input_tokens=7437,
        actual_heads=list(range(8)),GPU_F64_contractions=0,CPU_F64_contractions=0,reference_reuses=16,
        decision='Compare actual native all8 torch.bmm with one head-grid launch of unchanged Kahan128 AV/Neumaier64-w4 dQ arithmetic; sequential actual-head hybrid is a launch/materialization diagnostic. Reuse all16 represented F64 references and independently recompute each original head gate on CPU from retained actual output bits.',
        precision_semantics='Original represented BF16 A/B, native zero-head-stride B, BF16 output; same frozen inner dot/compensation source. Every head retains its individual reference RMS allowance1e-6, coordinate1.5BF16ULP, each-row.0045 and exact-zero budget0.',
        timing_semantics='Warmup1/repeats3 CUDA events include output allocation. Sequential control includes stack allocation/copy. Native+batch BF16 output retention and PTX/cubin inspection happen outside timed windows.',
        retention=dict(native_and_batch_BF16_output_cap_bytes=256*2**20,expected_output_payload_bytes=243695616,
            fresh_F64_arrays=0,compiled_artifact_cap_bytes=16*2**20),
        CPU_readout=dict(worker=str(readout),worker_sha256=original.sha(readout),
            executable=dict(path=str(executable),sha256=original.sha(executable)),NumPy_version=version,
            CPU_threads=1,math_threads=1,RSS_cap_bytes=512*2**20,AS_cap_bytes=2*2**30,inner_seconds=120,outer_seconds=150,
            CUDA_VISIBLE_DEVICES='',strategy='Mmap saved reference/output arrays and recompute one head at a time with frozen metric helpers. No CPU/GPU GEMMs. Retained candidate accuracy is computed independently even if GPU timing stopped its reported accuracy; slower-stop status still blocks performance promotion.'),
        independent_CPU_accuracy_required_before_qualification=True,complete_attention_VJP=False,full_geometry_qualification=False,
        training_quality_qualified=False,automatic_promotion=False,
        dispatch_dependency='One root-admitted G1/1CPU/16GiB host slot; cannot coexist with both208GiB GRPO allocations or controlled all6 training comparisons.',
        source_preparation_fixture_or_reference_scans=False)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    worker.plan_contract(prep,admitted)
    for field in ('head','gate','reference','time'):
        bad = copy.deepcopy(admitted)
        if field == 'head':bad['actual_heads'].pop()
        elif field == 'gate':bad['policy']['coordinate_BF16_ULP'] = 2.
        elif field == 'reference':bad['reference_reuses'] = 15
        else:bad['worker_seconds'] = 121
        try:worker.plan_contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Protected batch change accepted: '+field)
    inventory = worker.prior.capture.guard_owned_modules(prep)
    original.require(all(n not in sys.modules for n in ('torch','numpy','triton')),'Source-only preparation')
    inert = subprocess.run([str(executable),str(worker.__file__)],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0),'Pinned venv inert CLI')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Bounded source proof')
    proof_path = HERE/(prefix+'compensated-batch-CPU-proof-v1.json')
    original.write(proof_path,dict(status='HELD_ACTUAL8_HEAD_SOURCE_PASS_GPU_PENDING',source_only=True,framework_imports=False,default_CLI_inert=True,
        CPU_affinity=[46],math_threads=1,CUDA_VISIBLE_DEVICES='',peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,
        exact_original_operation_inverse=True,kernel_arithmetic_inverses=kernel_proof,actual_head_offset_and_zero_stride_positive_checks=True,
        protected_head_gate_reference_time_changes_rejected=True,owned_source_only_inventory=inventory,
        fixture_or_reference_bytes_rescanned=False,actual_GPU_or_independent_CPU_metric_evaluation=False))
    prep['CPU_source_proof'] = dict(path=str(proof_path),sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP,prep)
    manifest = original.read(HERE/(prefix+'compensated-broad-manifest-preparation-v1.json'))
    manifest.update(label='e2b_attention_bmm_alignment_actual_batch_resume_20261008_gpu1_v1',
        command=[str(executable),str(Path(worker.__file__)),'--run','--plan',str(HERE/(prefix+'compensated-batch-admitted-plan-v1.json')),'--output','{output}'],
        timeout_seconds=150,decision=prep['decision'],hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(worker.PREP):original.sha(worker.PREP)})
    mf = HERE/(prefix+'compensated-batch-manifest-preparation-v1.json')
    original.write(mf,manifest)
    print(json.dumps(dict(worker_sha256=original.sha(worker.__file__),kernel_sha256=original.sha(worker.kernels.__file__),
        preparation_sha256=original.sha(worker.PREP),manifest_sha256=original.sha(mf),proof_sha256=original.sha(proof_path),
        source_pins=len(pins),peak_RSS_bytes=hwm)))


if __name__ == '__main__':prepare()
