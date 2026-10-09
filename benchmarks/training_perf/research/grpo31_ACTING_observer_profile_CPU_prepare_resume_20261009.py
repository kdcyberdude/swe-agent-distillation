"""Held ACTING CPU source prep and C0-only small-metadata binder; no numerical scan."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import grpo31_ACTING_observer_profile_CPU_readout_resume_20261009 as reader

HERE,ROOT,PREFIX=reader.HERE,reader.ROOT,reader.PREFIX


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    require_size=Path(path).stat().st_size
    if require_size>2*2**20:raise ValueError('Small metadata2MiB bound')
    return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')


def prospective(mode):return HERE/(PREFIX+'CPU-'+mode+'-prospective-preparation-v1.json')


def cpu_manifest(prep,prep_path):
    return dict(kind='cpu',label=prep['CPU_job_label'],default_off=True,dispatch_allowed=False,
        root_authorized_once=False,gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=2,
        timeout_seconds=120,command=prep['command'],environment={},decision=prep['decision'],
        source_sha256={**prep['source_sha256'],str(prep_path):sha(prep_path)})


def source_prep():
    began=time.monotonic()
    supplement=read(HERE/(PREFIX+'controller-source-supplement-v2.json'))
    proof={}
    for mode in reader.MODES:
        gpu=read(HERE/(PREFIX+mode+'-GPU-preparation-v2.json'))
        sources={**gpu['source_sha256'],**supplement['source_sha256']}
        for path in (Path(__file__).resolve(),Path(reader.__file__).resolve(),Path(reader.original.__file__).resolve()):
            sources[str(path)]=sha(path)
            compile(ast.parse(path.read_text()),str(path),'exec')
        ready,actual,result=reader.route(mode)
        prep=dict(schema='ACTING_fixed_original_diagnostic_CPU_prospective_v1',default_off=True,
            dispatch_admitted=False,mode=mode,CPU_job_label='grpo31_ACTING_observer_profile_CPU_'+mode+'_resume_20261009_v1',
            source_sha256=sources,evidence=None,artifact=None,
            held_service_template=gpu['held_service_template'],fixed_original_operand=gpu['exact_original_operand'],
            command=['/usr/bin/python3',str(Path(reader.__file__).resolve()),'--run','--plan',str(actual),'--output',str(result)],
            decision='Earn original whole returned fixed ACTING diagnostic token/CURRENT/owner/cleanup checks after genuine mode C0; descriptive timing only.',
            resource_bounds=dict(CPU=1,math_threads=1,RAM_GiB=2,worker_seconds=110,queue_seconds=120),
            original_GPU_job_label='grpo31_ACTING_observer_profile_'+mode+'_resume_20261009_v2',
            actual_GPU_plan=str(HERE/(PREFIX+mode+'-admitted-plan-v2.json')),
            ready_preparation_path=str(ready),evidence_binding_required_after_GPU_C0=True,
            numerical_payload_sealing='Hash and verify retained numerical JSON only inside the separately root-admitted CPU readout; before/after file digests and complete capture inventory.',
            selected_CURRENT_thresholds={'mean_abs':.02,'max_abs':.10},
            BASE_only_one_returned_first_seed2_request=True,
            full_policy_quality_optimizer_K6_or_hardware_limit_authority=False)
        path=prospective(mode);write(path,prep)
        mfpath=HERE/(PREFIX+'CPU-'+mode+'-prospective-manifest-v1.json');write(mfpath,cpu_manifest(prep,path))
        proof[mode]=dict(prospective_preparation=dict(path=str(path),sha256=sha(path)),
            prospective_manifest=dict(path=str(mfpath),sha256=sha(mfpath)),source_count=len(sources))
    old=reader.original.receipt_case;new=reader.receipt_reader()
    constants=new.__code__.co_consts
    inverse=new.__code__.replace(co_consts=tuple('summary' if x=='request' else x for x in constants))
    if inverse!=old.__code__:raise ValueError('Receipt format inverse failed')
    write(HERE/(PREFIX+'CPU-source-proof-v1.json'),dict(schema='ACTING_CPU_source_only_receipt_inverse_proof_v1',
        routes='Chat format/path summary to request only; original terminal response.id comparison unchanged.',
        receipt_inverse_exact=True,original_density_parity_resident_activation_functions_reused=True,
        original_queue_CPU_admission_and110s_main_bytecode_unchanged=True,
        original_reader_sha256=sha(reader.original.__file__),new_reader_sha256=sha(reader.__file__),packets=proof,
        new_GPU_result_or_numerical_payload_reads=0,model_array_framework_GPU_HTTP_service_calls=0,
        CPU=dict(affinity=[45],AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(proof))


def bind_metadata(mode):
    # This path is permitted only after the immutable genuine GPU receipt and
    # cleanup. It reads no capture/resident/import/request numerical witnesses.
    prep=read(prospective(mode));require=reader.require
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prep['original_GPU_job_label']
    names={'GPU_job':queue/'job.json','GPU_launch':queue/'launch.json',
        'GPU_receipt':queue/'receipt.json','GPU_phase':queue/'worker/result.json'}
    objects={key:read(path) for key,path in names.items()}
    job,launch,receipt,phase=(objects[k] for k in names)
    require(receipt['exit_code']==0 and receipt['timed_out'] is False and receipt.get('resource_violation') is None
        and phase['error'] is None and phase['cleanup'] is not None and phase['mode']==mode,
        'Actual original mode C0 and exact cleanup are the metadata binding gate')
    require(launch['job_sha256']==sha(names['GPU_job']) and job['source_sha256']==launch['source_sha256'],
        'Actual GPU source/launch metadata closure')
    gpu_path=Path(prep['actual_GPU_plan']);gpu=read(gpu_path)
    require(job['source_sha256'].get(str(gpu_path))==sha(gpu_path),'Actual root GPUAP pin')
    artifact=Path(phase['service_artifact_root']);template=read(prep['held_service_template']['path'])
    require(artifact==Path(template['resource_request']['artifact_root']), 'Exact prospective fresh artifact')
    small={'service_manifest':artifact/'manifest.json','saved_owner':artifact/'parent_owned_v1.json',
        'service_launch':artifact/'parent_launch_attempt_v2.json',
        'runtime_admission':artifact/'profile-runtime-admission-v1.json'}
    all_metadata={**names,**small}
    size=sum(path.stat().st_size for path in all_metadata.values())+gpu_path.stat().st_size
    require(size<=8*2**20,'Exact closed small-metadata8MiB binder budget')
    prepared=copy.deepcopy(prep)
    prepared['schema']='ACTING_fixed_original_diagnostic_CPU_ready_v1'
    prepared['artifact']=str(artifact)
    prepared['evidence']={key:{'path':str(path),'sha256':sha(path)} for key,path in all_metadata.items()}
    prepared['source_sha256']={**prep['source_sha256'],str(prospective(mode)):sha(prospective(mode)),
        **gpu['source_sha256'],str(gpu_path):sha(gpu_path),
        **{str(path):sha(path) for path in all_metadata.values()}}
    prepared['evidence_binding_required_after_GPU_C0']=False
    ready=reader.route(mode)[0];write(ready,prepared)
    mf=HERE/(PREFIX+'CPU-'+mode+'-ready-manifest-v1.json');write(mf,cpu_manifest(prepared,ready))
    print(json.dumps(dict(ready_preparation_path=str(ready),ready_preparation_sha256=sha(ready),
        ready_manifest_path=str(mf),ready_manifest_sha256=sha(mf),small_metadata_bytes=size,
        new_numerical_witness_reads_or_hashes=0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-prep',action='store_true')
    parser.add_argument('--bind-metadata',choices=reader.MODES);args=parser.parse_args()
    if not args.source_prep and not args.bind_metadata:print('DEFAULT_OFF');return
    if os.sched_getaffinity(0)!={45}:raise ValueError('Bounded source/metadata binder CPU45 required')
    if args.source_prep:source_prep()
    else:bind_metadata(args.bind_metadata)


if __name__=='__main__':main()
