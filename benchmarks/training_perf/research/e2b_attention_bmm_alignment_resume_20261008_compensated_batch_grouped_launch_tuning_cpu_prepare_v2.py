"""Source-only future queued CPU audit, with late actual successful GPU bindings."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_launch_tuning_cpu_v2 as worker


def prepare(bind_actual=False):
    began = time.monotonic()
    original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
    original.require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Authorized tiny CPU44 source preparation/math1/emptyCUDA')
    if bind_actual:
        prep = original.read(worker.PREP)
        inputs = {key:dict(path=path,sha256=original.sha(path)) for key,path in prep['expected_actual_paths'].items()}
        receipt = original.read(inputs['receipt']['path'])
        runtime = original.read(inputs['operation_result']['path'])
        original.require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
            and runtime['completed'] is True and runtime['error'] is None,'Actual successful GPU closure before binding')
        inputs['retained_outputs'] = {arm:dict(path=r['path'],sha256=r['sha256'])
            for arm,r in runtime['cases'][0]['retained_faster_provisional_BF16_outputs'].items()}
        compiled = original.read(inputs['compiled_metadata']['path'])
        inputs['compiled_binaries'] = {name+'-'+kind:dict(path=link['path'],sha256=link['sha256'])
            for name,record in compiled.items() for kind,link in record['artifacts'].items()}
        draft = copy.deepcopy(prep)
        draft['actual_GPU_inputs'] = inputs
        actual_manifest = original.read(inputs['GPU_manifest']['path'])
        for path,digest in actual_manifest['source_sha256'].items():
            original.require(path not in draft['source_sha256'] or draft['source_sha256'][path] == digest,'Actual source pins agree with prepared sources')
            draft['source_sha256'][path] = digest
        for key,link in inputs.items():
            for record in link.values() if key in ('retained_outputs','compiled_binaries') else (link,):
                draft['source_sha256'][record['path']] = record['sha256']
        path = HERE/(worker.PREFIX+'actual-input-draft-v2.json')
        original.write(path,draft)
        print(json.dumps(dict(actual_input_draft=str(path),sha256=original.sha(path),default_off=True,dispatch_allowed=False)))
        return
    gpu_prep = worker.reader.worker.PREP
    held_gpu_mf = HERE/(worker.reader.worker.PREFIX+'manifest-preparation-v1.json')
    original.require(original.sha(gpu_prep) == 'e8afc978126e9fce6d5e72b3d11b0e15805022265d779e1748bb6da92a1f0a39'
        and original.sha(held_gpu_mf) == '3739f98c223287e3d16a1829aaf2f78f92857d0596c6dddb71606d1736efedcf','Frozen held six-launch GPU packet')
    gpu_plan = original.read(gpu_prep)
    pins = dict(gpu_plan['source_sha256'])
    for path in (gpu_prep,held_gpu_mf,Path(worker.__file__),Path(__file__).resolve()):pins[str(path)] = original.sha(path)
    executable = gpu_plan['CPU_readout']['executable']
    expected = dict(GPU_plan=str(HERE/(worker.reader.worker.PREFIX+'admitted-plan-v1.json')),
        GPU_manifest=str(HERE/(worker.reader.worker.PREFIX+'manifest-v1.json')))
    expected.update({key:str(worker.reader.JOB/suffix) for key,suffix in (('receipt','receipt.json'),('launch','launch.json'),
        ('operation_result','worker/operation-result.json'),('compiled_metadata','worker/compiled-kernel-metadata.json'))})
    for path in (Path(worker.__file__),Path(worker.reader.__file__)):compile(path.read_text(),str(path),'exec')
    witnesses = []
    count = worker.chunk_differences(b'\x00\x00\x01\x00\x00\x80',b'\x00\x00\x02\x00\x00\x00',7,511,witnesses)
    original.require(count == 2 and witnesses == [dict(head=7,row=1,column=0,actual_BF16_bits=1,expected_BF16_bits=2),
        dict(head=7,row=1,column=1,actual_BF16_bits=32768,expected_BF16_bits=0)]
        and worker.chunk_differences(b'\x00\x00',b'\x00\x00',0,0,[]) == 0,'Binary algorithm coordinate/head/endian/zero checks; no model fixture or arithmetic simulation')
    capped = [dict(index=i) for i in range(32)]
    original.require(worker.chunk_differences(b'\x01\x00',b'\x00\x00',0,0,capped) == 1 and len(capped) == 32,'Mismatch witness cap independently positive')
    prep = dict(schema='e2b_attention_dQ_launch_tuning_CPU_preparation_v2',default_off=True,dispatch_allowed=False,
        hold_reason='Actual successful GPU input binding and root free-core/source admission required',
        worker=str(Path(worker.__file__)),worker_sha256=original.sha(worker.__file__),source_sha256=pins,executable=executable,
        held_GPU_preparation=dict(path=str(gpu_prep),sha256=original.sha(gpu_prep)),
        held_GPU_manifest=dict(path=str(held_gpu_mf),sha256=original.sha(held_gpu_mf)),expected_actual_paths=expected,actual_GPU_inputs=None,
        CPU_threads=1,worker_threads=1,math_threads=1,CUDA_VISIBLE_DEVICES='',host_RAM_GiB=300/1024,
        RSS_cap_bytes=300*2**20,AS_limit_bytes=2**30,worker_seconds=120,queue_seconds=150,no_fixed_runtime_CPU_core=True,
        protected_original_policy=gpu_plan['policy'],frozen_kernel=gpu_plan['frozen_kernel'],launch_variants=gpu_plan['launch_variants'],
        retained_output_cap_bytes=512*2**20,comparison_chunk_cap_bytes=512*1024,
        decision='Audit actual source/archive/precision/alias/six-launch/compiled/timing/all8 byte evidence. Independently stream every retained faster changed-byte output against the qualified saved dQ golden; preserve provisional status until original saved F64 head gates are assessed later. Other outputs were not retained and their regressions are source-audited GPUreported evidence.',
        GPU_calls=0,framework_imports=False,new_F64_contractions=0,F64_array_reads=0,
        independent_all_six_output_arrays_available=False,strict_saved_reference_accuracy_recomputed=False,
        no_automatic_rejection_on_byte_change=True,source_preparation_payload_scans=False,
        source_preparation_CPU_core=44,source_preparation_shared_SMT_possible=True,controlled_timing_claim=False,automatic_promotion=False)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    admitted['actual_GPU_inputs'] = {key:dict(path=path,sha256='0'*64) for key,path in expected.items()}
    admitted['actual_GPU_inputs'].update(retained_outputs={},compiled_binaries={})
    for key in expected:
        link = admitted['actual_GPU_inputs'][key]
        admitted['source_sha256'][link['path']] = link['sha256']
    worker.plan_contract(prep,admitted)
    bad = copy.deepcopy(admitted)
    bad['protected_original_policy']['each_row_RMSE_over_reference_row_RMS'] = .005
    try:worker.plan_contract(prep,bad)
    except ValueError:pass
    else:raise ValueError('Original strict row policy mutation accepted')
    inventory = worker.reader.worker.base.prior.prior.capture.guard_owned_modules(dict(source_sha256=pins))
    inert = subprocess.run([executable['path'],str(Path(worker.__file__))],capture_output=True,text=True,timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False,framework_GPU_HTTP_calls=0)
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Pinned inert CLI and stdlib source-only proof')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    original.require(hwm <= 128*2**20 and time.monotonic()-began <= 120,'Tiny source preparation resource bound')
    proof_path = HERE/(worker.PREFIX+'reader-source-proof-v2.json')
    original.write(proof_path,dict(status='HELD_SIX_LAUNCH_CPU_SOURCE_PASS',CPU_affinity=[44],shared_SMT_possible=True,
        math_threads=1,CUDA_VISIBLE_DEVICES='',peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,
        framework_imports=False,numeric_fixture_golden_vendor_or_reference_hashes=False,default_CLI_inert=True,
        binary_algorithm_coordinate_endian_zero_and_witness_cap_checks=True,owned_source_inventory=inventory,
        GPU_closure_or_numerical_evaluation=False,protected_original_row_gate_rejection=True))
    prep['CPU_source_proof'] = dict(path=str(proof_path),sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP,prep)
    manifest = dict(label='e2b_attention_bmm_alignment_actual_dQ_launch_tuning_CPU_resume_20261008_v2',kind='cpu',gpus=[],
        command=[executable['path'],str(Path(worker.__file__)),'--run','--plan',str(HERE/(worker.PREFIX+'admitted-plan-v2.json')),'--output','{output}'],
        cpu_threads=1,worker_threads=1,max_gpu_memory_mib={},max_ram_gib=300/1024,timeout_seconds=150,environment={},
        decision=prep['decision'],default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'],str(worker.PREP):original.sha(worker.PREP)})
    mf = HERE/(worker.PREFIX+'manifest-preparation-v2.json')
    original.write(mf,manifest)
    print(json.dumps(dict(preparation_sha256=original.sha(worker.PREP),manifest_sha256=original.sha(mf),
        worker_sha256=original.sha(worker.__file__),proof_sha256=original.sha(proof_path),source_pins=len(prep['source_sha256']),peak_RSS_bytes=hwm)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind-actual',action='store_true')
    prepare(parser.parse_args().bind_actual)
