"""Prospective source-only CPU-reader packet; GPU outcome bindings remain late."""
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_cpu_v1 as worker


def prepare():
    began = time.monotonic()
    HERE,root = worker.HERE,worker.HERE.parents[2]
    require,read,sha,write = worker.require,worker.read,worker.sha,worker.write
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU46/math1/emptyCUDA/source-only')
    prefix = 'e2b-attention-bmm-alignment-resume-20261008-'
    ap,mf = [HERE/(prefix+'compensated-batch'+s) for s in ('-admitted-plan-v1.json','-manifest-v1.json')]
    require(sha(ap) == 'bf409bd8c2e7d0df16eb6f63dcedc59355f62c42440f336d35b778007f6d1b27'
        and sha(mf) == 'c48d3438d395c767dc66f6e8698fabe3f8a2ec1e716c1d4c29cdf6c512549293','Exact admitted GPU source bindings')
    gpu = read(ap)
    reader,executable = gpu['CPU_readout']['worker'],gpu['CPU_readout']['executable']
    require(sha(reader) == gpu['CPU_readout']['worker_sha256'] and sha(executable['path']) == executable['sha256'],'Already-frozen independent reader/executable')
    pins = {**gpu['source_sha256'],str(ap):sha(ap),str(mf):sha(mf)}
    for path in (Path(worker.__file__),Path(__file__).resolve()):pins[str(path)] = sha(path)
    prep = dict(schema='e2b_attention_actual_batch_CPU_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root admission only after successful actual GPU closure and complete four output/source bindings',
        worker=str(Path(worker.__file__)),worker_sha256=sha(worker.__file__),source_sha256=pins,
        reader=dict(path=reader,sha256=gpu['CPU_readout']['worker_sha256']),executable=executable,
        expected_GPU_plan=dict(path=str(ap),sha256=sha(ap)),expected_GPU_manifest=dict(path=str(mf),sha256=sha(mf)),
        expected_GPU_job=str(root/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_resume_20261008_gpu1_v1'),
        decision='Independently recompute all16 original per-head candidate/native contraction metrics from actual retained BF16 outputs and the16 saved represented F64 references. Verify successful GPU closure, complete input/output/source/binary bindings, resources, precision and strict gates without any new reference GEMMs.',
        CPU_threads=1,worker_threads=1,math_threads=1,host_RAM_GiB=.5,child_RSS_cap_bytes=512*2**20,
        AS_limit_bytes=2*2**30,child_seconds=120,worker_seconds=145,queue_seconds=150,CUDA_VISIBLE_DEVICES='',
        NumPy_version=gpu['CPU_readout']['NumPy_version'],original_per_head_policy=gpu['policy'],
        all_actual_heads=list(range(8)),operation_names=['forward-AV','backward-QK-1'],CPU_reference_GEMMs=0,GPU_calls=0,
        actual_GPU_input_binding_added_only_after_success=True,compiled_scope='Retained candidate head-grid kernels and last sequential handle per operation; exhaustive sequential-control JIT specialization coverage remains unestablished.',
        complete_attention_VJP=False,training_quality_qualified=False,automatic_promotion=False)
    valid = copy.deepcopy(prep)
    valid.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root.json',sha256='0'*64),
        actual_GPU_inputs={k:dict(path='/source-proof/'+k,sha256='0'*64) for k in ('receipt','launch','operation_result','compiled_metadata')})
    valid['actual_GPU_inputs']['outputs'] = {name:dict(path='/source-proof/'+name,sha256='0'*64) for name in ('AV-native','AV-batch','dQ-native','dQ-batch')}
    for link in [valid['root_source_admission'],*[valid['actual_GPU_inputs'][k] for k in ('receipt','launch','operation_result','compiled_metadata')],*valid['actual_GPU_inputs']['outputs'].values()]:
        valid['source_sha256'][link['path']] = link['sha256']
    worker.contract(prep,valid)
    for field in ('memory','head','gate'):
        bad = copy.deepcopy(valid)
        if field == 'memory':bad['child_RSS_cap_bytes'] += 1
        elif field == 'head':bad['all_actual_heads'].pop()
        else:bad['original_per_head_policy']['coordinate_BF16_ULP'] = 2.
        try:worker.contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Protected CPU contract change accepted '+field)
    for path in (Path(worker.__file__),Path(__file__).resolve()):compile(path.read_text(),str(path),'exec')
    inert = subprocess.run([executable['path'],str(worker.__file__)],capture_output=True,text=True,timeout=15)
    require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0),'Pinned venv inert default CPU launcher')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    require(hwm <= 128*2**20 and time.monotonic()-began <= 120 and all(n not in sys.modules for n in ('torch','numpy','triton')),'Bounded source-only CPU preparation')
    proof_path = HERE/(prefix+'compensated-batch-CPU-reader-source-proof-v1.json')
    write(proof_path,dict(status='HELD_CPU_READER_SOURCE_PASS_ACTUAL_GPU_INPUTS_PENDING',source_only=True,framework_imports=False,
        default_CLI_inert=True,CPU_affinity=[46],math_threads=1,CUDA_VISIBLE_DEVICES='',peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,
        protected_memory_head_gate_changes_rejected=True,actual_GPU_or_NumPy_evaluation=False))
    prep['CPU_source_proof'] = dict(path=str(proof_path),sha256=sha(proof_path))
    prep['source_sha256'][str(proof_path)] = sha(proof_path)
    write(worker.PREP,prep)
    manifest = dict(label='e2b_attention_bmm_alignment_actual_batch_CPU_resume_20261008_v1',kind='cpu',gpus=[],
        command=[executable['path'],str(Path(worker.__file__)),'--run','--plan',
            str(HERE/(prefix+'compensated-batch-CPU-reader-admitted-plan-v1.json')),'--output','{output}'],
        cpu_threads=1,worker_threads=1,max_ram_gib=.5,timeout_seconds=150,environment={},decision=prep['decision'],
        default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(worker.PREP):sha(worker.PREP)})
    manifest_path = HERE/(prefix+'compensated-batch-CPU-reader-manifest-preparation-v1.json')
    write(manifest_path,manifest)
    print(json.dumps(dict(worker_sha256=sha(worker.__file__),preparation_sha256=sha(worker.PREP),manifest_sha256=sha(manifest_path),
        proof_sha256=sha(proof_path),source_pins=len(pins),peak_RSS_bytes=hwm)))


if __name__ == '__main__':prepare()
