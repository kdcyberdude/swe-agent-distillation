"""Immutable CPU-validation/admitted Docker controller for the operation screen."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
from screen import sha,write,UUID

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
LABEL='adk-e2b-attention-warp-20261017-v65'


def read_spec(path,expected):
    if sha(path)!=expected:raise ValueError('Frozen operation spec changed')
    spec=json.loads(Path(path).read_text())
    if spec['schema']!='e2b-attention-warp/v65' or spec['label']!=LABEL or spec['uuid']!=UUID or spec['image']!=IMAGE:raise ValueError('Only the bounded original-GPU1 operation screen')
    if spec['limits']!=dict(relative_l2=.01,max_error_over_reference_rms=.1) or not spec['candidate_exact_control_required']:raise ValueError('Declared numerical requirements changed')
    for name,digest in spec['source_sha256'].items():
        if sha(name)!=digest:raise ValueError('Frozen operation input/source changed: '+name)
    for name in ('bundle','output','payload','runtime_source'):
        if not Path(spec[name]).resolve().is_relative_to(ART):raise ValueError('Private runtime paths required')
    audit=json.loads(Path(spec['capture_audit']).read_text())
    if not all(audit[key] for key in ('registered_tensors_equal','native_cache_verified','actual_full_model_trace_verified')):raise ValueError('Actual original-model capture closure required')
    retention=json.loads(Path(spec['capture_retention']).read_text())
    payload=[row for row in retention['external_payloads'] if row['path']==spec['payload']]
    if len(payload)!=1 or payload[0]['sha256']!=sha(spec['payload']) or payload[0]['bytes']!=Path(spec['payload']).stat().st_size:raise ValueError('Closed actual capture payload required')
    if sha(Path(spec['bundle'])/'control.cuh')!=sha(Path(spec['runtime_source'])/'include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh'):raise ValueError('Original current callback changed')
    return spec


def outer(spec,path,expected):
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    request=json.loads((job/'job.json').read_text())
    if request['gpus']!=[1] or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID or Path(os.environ.get('TMPDIR','')).resolve()!=(job/'tmp').resolve():raise PermissionError('Primary GPU queue admission required')
    output=Path(spec['output']);output.mkdir(exist_ok=False)
    cpus=','.join(map(str,sorted(os.sched_getaffinity(0))[:4]))
    command=['docker','run','--rm','--name','e2b-attention-warp-v65','--network','none',
        '--gpus','device='+UUID,'--cpus','4','--cpuset-cpus',cpus,'--memory','12g','--shm-size','1g']
    env=dict(CUDA_VISIBLE_DEVICES=UUID,ADK_MPK_ADMITTED=LABEL,PYTHONPATH=spec['bundle'],
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MAX_JOBS='1',TORCH_CUDA_ARCH_LIST='12.0',TRITON_CACHE_DIR='/out/cache/triton',
        TORCH_EXTENSIONS_DIR='/out/cache/extensions',CUDA_CACHE_PATH='/out/cache/cuda')
    for name,value in env.items():command+=['-e',name+'='+value]
    mounts=[(str(output),'/out',False),(str(output),str(output),False)]
    mounts += [(path,path,True) for path in spec['mounts']]
    for source,target,readonly in mounts:
        command+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if readonly else '')]
    command+=['--entrypoint','/usr/bin/timeout',IMAGE,'--signal=TERM','--kill-after=15s','180s',
        '/usr/bin/python3','-B',spec['bundle']+'/run.py','worker','--spec',str(path),'--spec-sha256',expected]
    write(output/'launch.json',dict(command=command,spec_sha256=expected))
    def stop(signum,frame):raise SystemExit(128+signum)
    previous=signal.signal(signal.SIGTERM,stop)
    try:subprocess.run(command,timeout=210,check=True)
    finally:
        subprocess.run(['docker','rm','-f','e2b-attention-warp-v65'],timeout=20,check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('worker',));parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--spec-sha256',required=True)
    args=parser.parse_args();spec=read_spec(args.spec,args.spec_sha256)
    for path,digest in spec['image_sources'].items():
        if sha(path)!=digest:raise ValueError('Original image backend source changed')
    try:
        from screen import worker
        worker(spec)
    except BaseException as error:
        write(Path(spec['output'])/'failure.json',dict(error_type=type(error).__name__,error=str(error),full_quality=False,speed_qualified=False))
        raise
