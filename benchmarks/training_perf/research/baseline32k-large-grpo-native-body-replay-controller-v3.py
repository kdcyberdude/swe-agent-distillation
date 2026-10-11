"""Direct actual GPU-queue controller; fixed-prefix diagnostic is default off."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v3')
ROOT,HERE = runtime.ROOT,runtime.HERE
ENTRY = Path(__file__).resolve()
require,read,sha,write = runtime.require,runtime.read,runtime.sha,runtime.write
LOCK_HELPER = HERE / 'grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v3.py'
PAID_CACHE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-retained-first-token-native-body-replay-v2/worker/cache'

def validate(plan):
    require(plan['operation'] == runtime.operation() and plan['controller'] == str(ENTRY)
        and plan['fixture'] == str(runtime.FIXTURE)
        and plan['gpus'] == list(range(6)) and plan['active_model_gpu'] == 5
        and plan['cpu_threads'] == 26 and plan['worker_threads'] == 8
        and plan['max_ram_gib'] == 168 and plan['timeout_seconds'] == 300,
        'Exact bounded detached native body diagnostic contract')
    require(plan['source_sha256'].get(str(ENTRY)) == sha(ENTRY)
        and plan['source_sha256'].get(str(Path(runtime.__file__).resolve())) == sha(runtime.__file__)
        and plan['source_sha256'].get(str(runtime.FIXTURE)) == sha(runtime.FIXTURE),
        'Pinned actual controller/runtime/input')
    return plan

def source_admission():
    plan = validate(read(runtime.PREP))
    admitted = read(runtime.AP)
    require(admitted['prepared_sha256'] == sha(runtime.PREP)
        and admitted['root_admission']['admitted'] is True
        and admitted['operation'] == runtime.operation(), 'Actual root authority for exact PREP')
    ref = admitted['root_admission']['review']
    review = read(ref['path'])
    require(sha(ref['path']) == ref['sha256'] and review['source_review_passed'] is True,
        'Fresh root source review')
    pins = dict(plan['source_sha256'],**{str(runtime.PREP):sha(runtime.PREP),str(runtime.AP):sha(runtime.AP),
        ref['path']:ref['sha256']})
    for name,digest in pins.items():
        path = Path(name)
        require(path.is_absolute() and path.is_relative_to(ROOT) and sha(path) == digest,
            'Exact source/input/root closure: ' + name)
    return plan,pins

def leases(output,plan,pins):
    output = Path(output).resolve()
    require(output.parent.parent == ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
        and output.name == 'worker' and not output.exists(), 'Actual new queue worker output')
    job,launch = read(output.parent/'job.json'),read(output.parent/'launch.json')
    command = [str(ROOT/'benchmarks/.venv/bin/python'),str(ENTRY),'--execute','--output',str(output)]
    expected = dict(command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ENTRY),'--execute','--output','{output}'],
        gpus=list(range(6)),cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        kind='diagnostic',source_sha256=pins)
    require(all(job.get(k) == v for k,v in expected.items()) and launch['pid'] == os.getpid()
        and launch['command'] == command and launch['source_sha256'] == pins
        and launch['gpus'] == list(range(6)) and launch['uuids'] == runtime.UUIDS
        and launch['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and set(launch['cores']) == os.sched_getaffinity(0) and len(launch['cores']) == 26
        and os.getsid(0) == os.getpgrp() == os.getpid()
        and os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(runtime.UUIDS),
        'Actual owned six-card queue process/argv/affinity/source identity')
    # Compile exactly the existing inherited-open-description lock check.
    tree = ast.parse(LOCK_HELPER.read_bytes())
    function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == 'inherited')
    namespace = dict(Path=Path,os=os,require=require)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(LOCK_HELPER),'exec'),namespace)
    lab = ROOT/'grpo_workstation_lab/orchestration'
    fds = [namespace['inherited'](lab/'lease.lock','READ')]
    fds += [namespace['inherited'](lab/'gpu-leases'/(uuid+'.lock'),'WRITE') for uuid in runtime.UUIDS]
    return dict(queue_PID=os.getpid(),boot_id=launch['boot_id'],gpus=list(range(6)),
        model_gpu=5,uuids=runtime.UUIDS,inherited_lease_FDs=fds,queue_job_sha256=sha(output.parent/'job.json'))

def environment(output):
    for key in list(os.environ):
        if key.startswith(('VLLM_','GRPO_LAB_')) or key in ('PYTHONPATH','PYTHONHOME'):
            os.environ.pop(key)
    cache = Path(output)/'cache'
    cache.mkdir()
    require(PAID_CACHE.is_dir() and not PAID_CACHE.is_symlink() and PAID_CACHE.stat().st_uid == os.getuid()
        and read(PAID_CACHE.parent.parent/'receipt.json')['exit_code'] == 1,
        'Only owned finalized v2 cache, native loader validates model/config/source keys')
    rpc = Path(tempfile.mkdtemp(prefix='grpo-bdy-',dir='/tmp'))
    identity = rpc.stat()
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=runtime.UUIDS[5],
        VLLM_USE_V2_MODEL_RUNNER='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        VLLM_RPC_BASE_PATH=str(rpc),VLLM_CACHE_ROOT=str(PAID_CACHE/'vllm'),
        TORCHINDUCTOR_CACHE_DIR=str(PAID_CACHE/'inductor'),CUDA_CACHE_PATH=str(PAID_CACHE/'cuda'),
        VLLM_ALLOW_INSECURE_SERIALIZATION='1',
        TMPDIR=str(rpc),PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(HERE))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '8'
    return rpc,(identity.st_dev,identity.st_ino,identity.st_uid)

def cleanup_rpc(rpc,identity):
    current = rpc.stat()
    require(rpc.parent == Path('/tmp') and rpc.name.startswith('grpo-bdy-') and not rpc.is_symlink()
        and (current.st_dev,current.st_ino,current.st_uid) == identity
        and current.st_uid == os.getuid(), 'Only this invocation owned private RPC directory')
    shutil.rmtree(rpc)

def execute(output):
    require(Path(sys.executable).resolve() == (ROOT/'benchmarks/.venv/bin/python').resolve(),
        'Pinned original actor benchmark interpreter')
    plan,pins = source_admission()
    ownership = leases(output,plan,pins)
    fixture = runtime.check_fixture(read(runtime.FIXTURE))
    model = Path(plan['checkpoint_identity']['path'])
    identity = model.stat()
    require([identity.st_dev,identity.st_ino,identity.st_size,identity.st_mtime_ns,identity.st_ctime_ns]
        == plan['checkpoint_identity']['stat'], 'Earned full-content model identity remains stable')
    output = Path(output);output.mkdir()
    write(output/'queue-ownership.json',ownership)
    rpc,identity = environment(output)
    write(output/'RPC-directory.json',dict(path=str(rpc),created_stat=identity,
        socket_UUID_bytes=36,maximum_address_bytes=107,actual_maximum_socket_path_bytes=len(str(rpc).encode())+1+36,
        compile_and_model_cache_path=str(PAID_CACHE),
        private_local_RPC_callable_serialization=True))
    start = time.monotonic()
    try:
        result = runtime.run_native(output,fixture)
        write(output/'result.json',dict(result,actual_seconds=time.monotonic()-start,source_sha256=pins))
        return result
    except BaseException as exc:
        write(output/'failure.json',dict(checked_at_UTC=runtime.utc(),actual_seconds=time.monotonic()-start,
            error_type=type(exc).__name__,error=str(exc)[:2000],optimizer_steps=0,new_rollouts=0,
            complete_cycles=0,MFU=None,source_sha256=pins))
        raise
    finally:
        # run_native restores its observer and shuts down EngineCore before returning.
        cleanup_rpc(rpc,identity)
        write(output/'RPC-directory-cleanup.json',dict(path=str(rpc),removed=True,
            owned_inode_checked=True,cache_outputs_retained=True))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.execute:
        require(args.output is None,'Default off has no output or workload')
        print('{"default_off":true,"GPU_framework_calls":0}')
        return
    require(args.output is not None,'Actual queue-bound output required')
    execute(args.output)

if __name__ == '__main__':
    main()
