"""One-CPU source-only held broad hybrid packet; no framework or fixture scans."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_broad as worker


def prepare():
    began = time.monotonic()
    original,here,root = worker.original,worker.HERE,worker.ROOT
    original.require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'CPU46 source-only/math1/emptyCUDA')
    tags = {1:'capture-allheads',5:'capture-geometry-rank5'}
    labels = {1:'e2b_attention_bmm_alignment_actual_allheads_resume_20261008_gpu1_v3',
              5:'e2b_attention_bmm_alignment_actual_geometry_rank5_resume_20261008_gpu1_v3'}
    expected = {
        1:('7d71d6fd7993fcd3a79d3f904bee019b564b320e78de99bbcab1d049b6659329','324039ff58d5fac83d2c7081b9de7097de77db374e95809a1b287c68aee6241d'),
        5:('b06d3c72f28b65a60ad099655f423e3a0eea3408abaa7ae582aac4b1cc784ea4','7f661449ddf9dadcb3e1bbccf6ad6d4bd1099ae00713de4cd7b8373fdd95feaa'),
    }
    pins,bindings,audits,dispatch = {},{},{},[]
    prefix = 'e2b-attention-bmm-alignment-resume-20261008-'
    for rank in (1,5):
        tag,job = tags[rank],root/'benchmarks/results/training_perf/gpu_queue/jobs'/labels[rank]
        ap,mf = [here/(prefix+tag+suffix) for suffix in ('-admitted-plan-v3.json','-manifest-v3.json')]
        audit_path,receipt_path = [here/(prefix+tag+suffix) for suffix in ('-readout-result-v3.json','-readout-CPU-receipt-v3.json')]
        ap_sha,mf_sha = [original.sha(p) for p in (ap,mf)]
        original.require((ap_sha,mf_sha) == expected[rank], 'Root-admitted capture binding')
        audit,receipt = original.read(audit_path),original.read(receipt_path)
        n,heads = worker.capture.CASES[rank]
        original.require(audit['status'] == 'ACTUAL_SELECTED_GLOBAL_AV_DQ_HEADS_RETAINED' and audit['capture_verified'] is True
            and audit['actual_owned_import_closure_complete'] is True and audit['actual_fixture_rank'] == rank
            and audit['represented_heads'] == heads and audit['input_tokens'] == n
            and receipt['exit_code'] == 0 and receipt['output_sha256'] == original.sha(audit_path)
            and receipt['CPU_affinity'] == [46] and receipt['peak_RSS_bytes'] <= 300*2**20, 'Earned bounded actual capture audit')
        pins.update(original.read(ap)['source_sha256'])
        for path in (ap,mf,audit_path,receipt_path,job/'job.json',job/'launch.json',job/'receipt.json',
                     job/'worker/executed-plan.json',job/'worker/capture-result.json'):
            pins[str(path)] = original.sha(path)
        # These payload digests were streamed by the successful frozen reader. Do not repeat GB scans in source preparation.
        for row in audit['operations']:
            pins[row['proof']['path']] = row['proof']['sha256']
        bindings[str(rank)] = dict(job=str(job),plan=dict(path=str(ap),sha256=ap_sha),manifest=dict(path=str(mf),sha256=mf_sha),audit_path=str(audit_path))
        audits[str(rank)] = dict(path=str(audit_path),sha256=original.sha(audit_path))
        dispatch.append(dict(actual_fixture_rank=rank,command=receipt['command'],actual_output_sha256=receipt['output_sha256'],
            actual_CPU_receipt=dict(path=str(receipt_path),sha256=original.sha(receipt_path)),
            CPU_threads=1,math_threads=1,CUDA_VISIBLE_DEVICES='',AS_limit_bytes=2**30,
            RSS_cap_bytes=300*2**20,inner_timeout_seconds=120,outer_timeout_seconds=150))
    launch_audit_path = here/(prefix+'compensated-launch-readout-result-v1.json')
    kahan_audit_path = here/(prefix+'compensated-readout-result-v1.json')
    launch_audit,kahan_audit = [original.read(p) for p in (launch_audit_path,kahan_audit_path)]
    original.require(launch_audit['status'] == 'ACTUAL_NEUMAIER64_W4_AV_DQ_GATES_PASS_HEAD0'
        and launch_audit['reference_header_SHA_and_operand_binding_verified'] is True
        and launch_audit['actual_owned_import_closure_complete'] is True, 'Earned reusable reference binding and dQ hypothesis')
    original.require(kahan_audit['actual_owned_import_closure_complete'] is True and next(
        row for row in kahan_audit['cases'] if row['name'] == 'forward-AV')['numerical']['BF16_chunk128_FP32_Kahan']['coordinate_and_each_row_gates_pass'], 'Earned AV hypothesis')
    inherited = original.read(here/(prefix+'compensated-launch-preparation-v1.json'))['source_sha256']
    for path,digest in inherited.items():
        if '/site-packages/' in path:
            pins[path] = digest
    for entry in launch_audit['owned_module_inventory'].values():
        pins[entry['path']] = entry['sha256']
    references = launch_audit['retained_F64_references']
    original.require(set(references) == set(worker.NAMES), 'Exactly two qualified reusable references')
    for ref in references.values():
        pins[ref['path']] = ref['sha256']
    for path in (Path(worker.__file__),Path(__file__).resolve(),launch_audit_path,kahan_audit_path,
                 here/'e2b_attention_bmm_alignment_resume_20261008_compensated_launch_readout.py',
                 here/(prefix+'compensated-launch-readout-CPU-receipt-v2.json')):
        pins[str(path)] = original.sha(path)
    prep = dict(schema='e2b_attention_bmm_broad_hybrid_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root source/live-owner/shared-host admission required for the prespecified actual18case hybrid screen',
        physical_GPU=1,UUID=worker.UUID,CPU_threads=1,host_RAM_GiB=16,GPU_added_cap_MiB=12288,allocator_GiB=11,
        worker_seconds=240,queue_seconds=270,worker=str(Path(worker.__file__)),worker_sha256=original.sha(worker.__file__),
        policy=json.loads(json.dumps(worker.POLICY)),source_sha256=pins,capture_bindings=bindings,
        successful_capture_evidence=audits,reusable_head0_references=references,
        reference_generation_evidence=dict(path=str(launch_audit_path),sha256=original.sha(launch_audit_path)),
        arithmetic_evidence=[dict(path=str(p),sha256=original.sha(p)) for p in (kahan_audit_path,launch_audit_path)],
        expected_cases=[dict(actual_fixture_rank=rank,actual_head=head,name=name,input_tokens=worker.capture.CASES[rank][0])
                        for rank in (1,5) for name in worker.NAMES for head in worker.capture.CASES[rank][1]],
        decision='Screen fixed Kahan128 AV and Neumaier64-w4 dQ on every actual rank1 head and actual rank5 head0 geometry against captured/native controls and shared represented F64 references. Keep all failures; no tolerance changes, omitted heads, training integration or promotion.',
        arithmetic_hypothesis='Frozen Kahan128 passes head0 AV with0 original-gate failures; frozen BK16/chunk32 Neumaier64-w4 passes head0 dQ with0. Native133/278 cancellation outliers remain controls. New actual heads and N8126 must independently pass unchanged budgets.',
        performance_hypothesis='Measured head0 Kahan128 AV ratio .777582 and Neumaier64-w4 dQ ratio .970653 leave provisional gains worth this broader screen. Geometry/head extension reuses both frozen kernels; output allocation is inside every timed invocation.',
        reference_budget=dict(CPU_F64_contractions=0,maximum_new_GPU_F64_contractions=18,maximum_cached_references=2,
            retained_reference_payload_bytes=553959424,retained_reference_cap_bytes=576*2**20,
            reuse_rule='Exact extracted actual head A/B byte SHA, shape, dtype, Torchgit and mathematical contract; otherwise generate one fresh G1 F64 contraction. Each reference is shared by native/captured/candidate and retained.',
            cost_reason='Head0 cannot establish all-head or geometry correctness. No CPU GEMMs; two previous references are reused only on exact represented inputs. Sequential G1 FP64+metrics are bounded240s total; incomplete jobs remain unqualified.'),
        capture_semantics=dict(layer=4,initial_adapters=True,global_target_tokens=672,loss_multiplier_world=6,
            optimizer_updates=0,DDP_allreduce=False,rank5_inherited_VJP_scope_text_mislabels_rank1=True,
            actual_rank_selectors_and_source_forks_verified=True,full_six_VJP_claim=False),
        qualification=dict(controlled_timing=False,complete_attention_VJP=False,quality_qualified=False,automatic_promotion=False),
        dispatch_dependency='One root-admitted G1/1CPU/16GiB host slot after capture closure and before both GRPO jobs consume208GiB; cannot coexist with the full shared-host allocation.',
        compiled_artifact_policy='Retain up to4 actually launched kernel PTX/cubin pairs under16MiB plus resource metadata outside timing. This prospectively fixes the earlier binary-artifact limitation.',
        source_preparation_fixture_byte_scans=False)
    code = worker.source()
    compile(Path(worker.__file__).read_text(),str(worker.__file__),'exec')
    compile(code,str(worker.__file__)+':generated','exec')
    original.require(worker.inverse(code) == worker.original_run_source(),'Exact shape/head wrapper inverse to frozen original operation')
    original.require(code.index('owned_modules = guard_owned_modules(plan)') < code.index('torch.cuda.set_per_process_memory_fraction')
        and 'reference = torch.mm(a.double(), b.double())' not in code and 'actual_head=case[\'head\']' in code, 'Generalization/reference/source-guard seams')
    prep['source_fork_sha256'] = hashlib.sha256(code.encode()).hexdigest()
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64),capture_audits=audits)
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    worker.plan_contract(prep,admitted)
    for mutate in ('tolerance','head','geometry','time','reference_budget'):
        bad = copy.deepcopy(admitted)
        if mutate == 'tolerance':bad['policy']['coordinate_BF16_ULP'] = 2.
        elif mutate == 'head':bad['expected_cases'].pop()
        elif mutate == 'geometry':bad['expected_cases'][-1]['input_tokens'] = 7437
        elif mutate == 'time':bad['worker_seconds'] = 241
        else:bad['reference_budget']['maximum_new_GPU_F64_contractions'] = 19
        try:worker.plan_contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Protected contract mutation accepted: '+mutate)
    inventory = worker.capture.guard_owned_modules(prep)
    original.require(all(name not in sys.modules for name in ('torch','numpy','triton')),'Source-only proof, no frameworks')
    inert = subprocess.run([sys.executable,str(worker.__file__)],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0),'Inert default CLI')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Source preparation resource bound')
    proof_path = here/(prefix+'compensated-broad-CPU-proof-v1.json')
    original.write(proof_path,dict(status='HELD_BROAD_HYBRID_SOURCE_PASS_GPU_PENDING',CPU_affinity=[46],CUDA_VISIBLE_DEVICES='',math_threads=1,
        peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,source_only=True,framework_imports=False,
        default_CLI_inert=True,source_fork_sha256=prep['source_fork_sha256'],exact_original_operation_inverse=True,
        protected_tolerance_head_geometry_time_reference_mutations_rejected=True,actual_capture_audits=audits,
        source_only_owned_inventory=inventory,fixture_bytes_rescanned=False,actual_F64_or_candidate_evaluation=False))
    prep['CPU_source_proof'] = dict(path=str(proof_path),sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP,prep)
    manifest = original.read(here/(prefix+'compensated-launch-manifest-preparation-v1.json'))
    manifest.update(label='e2b_attention_bmm_alignment_actual_broad_hybrid_resume_20261008_gpu1_v1',
        command=[str(root/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',
                 str(here/(prefix+'compensated-broad-admitted-plan-v1.json')),'--output','{output}'],
        timeout_seconds=270,decision=prep['decision'],hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(worker.PREP):original.sha(worker.PREP)})
    manifest_path = here/(prefix+'compensated-broad-manifest-preparation-v1.json')
    original.write(manifest_path,manifest)
    dispatch_path = here/(prefix+'capture-broad-audit-dispatch-v1.json')
    original.write(dispatch_path,dict(schema='e2b_attention_actual_broad_capture_CPU_dispatch_v1',status='ACTUAL_BOTH_AUDITS_PASS',
        frozen_reader=dict(path=str(here/'e2b_attention_bmm_alignment_resume_20261008_capture_allheads_readout_v3.py'),
            sha256=original.sha(here/'e2b_attention_bmm_alignment_resume_20261008_capture_allheads_readout_v3.py')),jobs=dispatch,
        no_GPU_framework_calls=True,qualification='Actual source/operand retention only; no candidate arithmetic/training promotion'))
    print(json.dumps(dict(worker_sha256=original.sha(worker.__file__),preparation_sha256=original.sha(worker.PREP),
        manifest_sha256=original.sha(manifest_path),proof_sha256=original.sha(proof_path),dispatch_sha256=original.sha(dispatch_path),
        source_pins=len(pins),peak_RSS_bytes=hwm,source_inverse=True)))


if __name__ == '__main__':
    prepare()
