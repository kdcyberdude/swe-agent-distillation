"""Source-only held queued CPU audit; append actual closed inputs only when available."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_cpu_v1 as worker


def prepare(bind_actual=False):
    began = time.monotonic()
    original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
    original.require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One authorized CPU/source-only/math1/emptyCUDA')
    prefix = worker.PREFIX
    if bind_actual:
        prep = original.read(worker.PREP)
        inputs = {}
        for key,suffix in (('receipt','receipt.json'),('launch','launch.json'),('operation_result','worker/operation-result.json'),
                           ('compiled_metadata','worker/compiled-kernel-metadata.json')):
            path = worker.reader.JOB/suffix
            inputs[key] = dict(path=str(path),sha256=original.sha(path))
        receipt = original.read(inputs['receipt']['path'])
        result = original.read(inputs['operation_result']['path'])
        original.require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and result['completed'] is True and result['error'] is None,'Actual successful closure before binding')
        draft = copy.deepcopy(prep)
        draft['actual_GPU_inputs'] = inputs
        for link in inputs.values():draft['source_sha256'][link['path']] = link['sha256']
        path = HERE/(prefix+'actual-input-draft-v1.json')
        original.write(path,draft)
        print(json.dumps(dict(actual_input_draft=str(path),sha256=original.sha(path),default_off=True,dispatch_allowed=False)))
        return
    gpu_prefix = worker.reader.PREFIX
    gpu_ap,gpu_mf = [HERE/(gpu_prefix+s) for s in ('admitted-plan-v1.json','manifest-v1.json')]
    original.require(original.sha(gpu_ap) == '03237444b9ff09f46ab5231bfd43d5f90aca4679d5d2a06bead78df48319debd'
        and original.sha(gpu_mf) == '8d75006c70b84f5ce4a3158ffb5c23c00464c14d8e05d01a6d77b57b803c6834','Exact actual GPU admission/manifest')
    gpu_plan,gpu_manifest = original.read(gpu_ap),original.read(gpu_mf)
    pins = dict(gpu_manifest['source_sha256'])
    executable = ROOT/'benchmarks/.venv/bin/python'
    for path in (gpu_ap,gpu_mf,Path(worker.__file__),Path(__file__).resolve(),Path(worker.reader.__file__),executable):
        pins[str(path)] = original.sha(path)
    prep = dict(schema='e2b_attention_grouped_CPU_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Successful actual GPU input binding and root source/free-CPU admission required; no borrowed leased core',
        worker=str(Path(worker.__file__)),worker_sha256=original.sha(worker.__file__),
        executable=dict(path=str(executable),sha256=original.sha(executable)),source_sha256=pins,
        expected_GPU_plan=dict(path=str(gpu_ap),sha256=original.sha(gpu_ap)),
        expected_GPU_manifest=dict(path=str(gpu_mf),sha256=original.sha(gpu_mf)),expected_GPU_job=str(worker.reader.JOB),
        actual_GPU_inputs=None,CPU_threads=1,worker_threads=1,math_threads=1,CUDA_VISIBLE_DEVICES='',
        host_RAM_GiB=300/1024,child_RSS_cap_bytes=300*2**20,AS_limit_bytes=2**30,child_seconds=120,queue_seconds=150,
        no_fixed_CPU_core=True,GPU_calls=0,framework_imports=False,new_F64_contractions=0,F64_array_reads=0,
        decision='Verify actual grouped G1 closure, all declared archived inputs/sources/binaries, original native/old/grouped timing and every actual8-head exact-byte comparison. Inherit original strict numerical gates only for unchanged qualified output bytes; no numerical recomputation or training promotion.',
        protected_original_policy=gpu_plan['policy'],reader=dict(path=str(Path(worker.reader.__file__)),sha256=original.sha(worker.reader.__file__)),
        full_geometry_qualification=False,training_quality_qualified=False,automatic_promotion=False,
        source_preparation_payload_scans=False)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    admitted['actual_GPU_inputs'] = {key:dict(path=str(worker.reader.JOB/suffix),sha256='0'*64)
        for key,suffix in (('receipt','receipt.json'),('launch','launch.json'),('operation_result','worker/operation-result.json'),('compiled_metadata','worker/compiled-kernel-metadata.json'))}
    for link in admitted['actual_GPU_inputs'].values():admitted['source_sha256'][link['path']] = link['sha256']
    worker.plan_contract(prep,admitted)
    for field in ('child_seconds','child_RSS_cap_bytes','protected_original_policy'):
        bad = copy.deepcopy(admitted)
        if field == 'protected_original_policy':bad[field]['exact_BF16_output_mismatch_budget'] = 1
        else:bad[field] += 1
        try:worker.plan_contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Protected CPU audit change accepted: '+field)
    for path in (Path(worker.__file__),Path(worker.reader.__file__)):compile(path.read_text(),str(path),'exec')
    inventory = worker.reader.worker.prior.prior.capture.guard_owned_modules(dict(source_sha256=pins))
    inert = subprocess.run([str(executable),str(worker.__file__)],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0)
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Inert pinned CLI and framework-free proof')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Bounded source proof')
    proof = HERE/(prefix+'source-proof-v1.json')
    original.write(proof,dict(status='HELD_GENERIC_SINGLE_CPU_GROUPED_AUDIT_SOURCE_PASS',CPU_affinity=sorted(os.sched_getaffinity(0)),
        peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,math_threads=1,CUDA_VISIBLE_DEVICES='',
        source_only=True,default_CLI_inert=True,framework_imports=False,payload_bytes_rescanned=False,
        no_fixed_CPU_core=True,owned_inventory=inventory,protected_time_memory_exact_budget_rejections=True,actual_GPU_input_binding=False))
    prep['CPU_source_proof'] = dict(path=str(proof),sha256=original.sha(proof))
    prep['source_sha256'][str(proof)] = original.sha(proof)
    original.write(worker.PREP,prep)
    manifest = dict(label='e2b_attention_bmm_alignment_actual_batch_grouped_CPU_resume_20261008_v1',gpus=[],kind='cpu',
        command=[str(executable),str(Path(worker.__file__)),'--run','--plan',str(HERE/(prefix+'admitted-plan-v1.json')),'--output','{output}'],
        cpu_threads=1,worker_threads=1,max_gpu_memory_mib={},max_ram_gib=300/1024,timeout_seconds=150,environment={},
        diagnostic_timing=True,decision=prep['decision'],default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(worker.PREP):original.sha(worker.PREP)})
    mf = HERE/(prefix+'manifest-preparation-v1.json')
    original.write(mf,manifest)
    print(json.dumps(dict(preparation_sha256=original.sha(worker.PREP),manifest_sha256=original.sha(mf),
        worker_sha256=original.sha(worker.__file__),proof_sha256=original.sha(proof),source_pins=len(prep['source_sha256']),peak_RSS_bytes=hwm)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind-actual',action='store_true')
    prepare(parser.parse_args().bind_actual)
