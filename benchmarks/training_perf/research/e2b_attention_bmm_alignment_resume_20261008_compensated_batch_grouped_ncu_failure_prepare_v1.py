"""Source-only held generic CPU first-error audit; no live/archive fixture hashing."""
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_ncu_failure_readout_v1 as reader


def prepare():
    began = time.monotonic()
    original,HERE,ROOT = reader.original,reader.HERE,reader.ROOT
    original.require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Authorized one-CPU source-only/math1/emptyCUDA')
    ap,mf = [HERE/(reader.worker.PREFIX+s) for s in ('admitted-plan-v1.json','manifest-v1.json')]
    original.require(original.sha(ap) == 'bb8b0ff40e4f710aed156147aba58b87cbfdfd8b2cc9235faa8a4e9d0bd12247'
        and original.sha(mf) == 'c62902dd82c5a665dac48678f9a87d44f019201df5d159fbe694037a5beaa697','Exact failed actual profiling admission')
    receipt,outer = original.read(reader.JOB/'receipt.json'),original.read(reader.JOB/'worker/profile-worker-receipt.json')
    original.require(receipt['exit_code'] == 1 and receipt['timed_out'] is False and outer['completed'] is False,'Actual closed first failure before held CPU packet')
    gpu_manifest = original.read(mf)
    pins = dict(gpu_manifest['source_sha256'])
    for link in outer['artifacts'].values():pins[link['path']] = link['sha256']
    executable = ROOT/'benchmarks/.venv/bin/python'
    small = [ap,mf,reader.JOB/'receipt.json',reader.JOB/'launch.json',reader.JOB/'worker/profile-worker-receipt.json',
        Path(reader.__file__),Path(__file__).resolve(),executable]
    for path in small:pins[str(path)] = original.sha(path)
    compile(Path(reader.__file__).read_text(),str(reader.__file__),'exec')
    prep = dict(schema='e2b_attention_ncu_permission_failure_CPU_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root free CPU/source admission required; retain actual first profiler permission failure',
        worker=str(Path(reader.__file__)),worker_sha256=original.sha(reader.__file__),source_sha256=pins,
        executable=dict(path=str(executable),sha256=original.sha(executable)),
        GPU_plan=dict(path=str(ap),sha256=original.sha(ap)),GPU_manifest=dict(path=str(mf),sha256=original.sha(mf)),
        expected_GPU_job=str(reader.JOB),CPU_threads=1,worker_threads=1,math_threads=1,CUDA_VISIBLE_DEVICES='',
        host_RAM_GiB=300/1024,AS_limit_bytes=2**30,RSS_cap_bytes=300*2**20,worker_seconds=120,queue_seconds=150,
        framework_imports=False,GPU_calls=0,new_F64_contractions=0,new_numerical_checks=False,
        decision='Verify and retain the sole actual ERR_NVGPUCTRPERM failure with original C1 receipt/log, archived worker/source/input closure, preserved leases and restored child precision. Mark counters unavailable; preserve prior independently qualified eight-head bytes and ordinary timings separately.',
        no_permission_change_or_retry=True,source_preparation_payload_hashes=False,full_training_qualification=False,
        actual_counter_data_available=False,automatic_promotion=False)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    reader.plan_contract(prep,admitted)
    bad = copy.deepcopy(admitted)
    bad['no_permission_change_or_retry'] = False
    try:reader.plan_contract(prep,bad)
    except ValueError:pass
    else:raise ValueError('Counter permission/retry change accepted')
    inventory = reader.worker.base.prior.prior.capture.guard_owned_modules(dict(source_sha256=pins))
    inert = subprocess.run([str(executable),str(Path(reader.__file__))],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0)
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Pinned inert failure CLI; no frameworks')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Bounded source preparation')
    proof = HERE/(reader.PREFIX+'source-proof-v1.json')
    original.write(proof,dict(status='HELD_NCU_FIRST_PERMISSION_FAILURE_CPU_SOURCE_PASS',CPU_affinity=sorted(os.sched_getaffinity(0)),
        math_threads=1,CUDA_VISIBLE_DEVICES='',peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,
        framework_imports=False,GPU_calls=0,live_or_archive_fixture_hashes=False,default_CLI_inert=True,
        no_permission_change_or_retry_protected=True,owned_source_inventory=inventory))
    prep['CPU_source_proof'] = dict(path=str(proof),sha256=original.sha(proof))
    prep['source_sha256'][str(proof)] = original.sha(proof)
    original.write(reader.PREP,prep)
    manifest = dict(label='e2b_attention_bmm_alignment_actual_batch_grouped_ncu_failure_CPU_resume_20261008_v1',
        kind='cpu',gpus=[],command=[str(executable),str(Path(reader.__file__)),'--run','--plan',str(HERE/(reader.PREFIX+'admitted-plan-v1.json')),'--output','{output}'],
        cpu_threads=1,worker_threads=1,max_gpu_memory_mib={},max_ram_gib=300/1024,timeout_seconds=150,environment={},
        decision=prep['decision'],default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(reader.PREP):original.sha(reader.PREP)})
    mf_path = HERE/(reader.PREFIX+'manifest-preparation-v1.json')
    original.write(mf_path,manifest)
    print(json.dumps(dict(preparation_sha256=original.sha(reader.PREP),manifest_sha256=original.sha(mf_path),
        reader_sha256=original.sha(reader.__file__),proof_sha256=original.sha(proof),source_pins=len(prep['source_sha256']),peak_RSS_bytes=hwm)))


if __name__ == '__main__':prepare()
