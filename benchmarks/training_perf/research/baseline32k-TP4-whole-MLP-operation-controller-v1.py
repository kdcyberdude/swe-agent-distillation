"""Default-off direct-only four-rank packed/r32 operation; no framework imports."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as XML

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197')
IMAGE = 'sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c'
COPY_PARENT = HERE/'baseline32k-unsloth-E2B-copy-profile-controller-v12.py'
LEASE_WORKER = HERE/'baseline32k-current-pm20-GPU0-preflight-worker-v1.py'
WORKER = HERE/'baseline32k-TP4-whole-MLP-operation-worker-v1.py'
SHAPE_HELPER = HERE/'baseline32k-TP4-real-projection-operation-worker-v1.py'
MODEL_CONFIG = ROOT/'benchmarks/results/training_perf/unsloth-large-QAT-model-metadata-v2/config.json'
PREP = HERE/'baseline32k-TP4-whole-MLP-operation-worker-PREP-v1.json'
ORIGINAL = HERE/'baseline32k-TP4-packed-LoRA-operation-worker-v1.py'
DIRECT_GUARD = HERE/'baseline32k-TP4-current-fabric-worker-v7.py'
DIRECT_PARENT = HERE/'baseline32k-TP4-current-fabric-controller-v7.py'
NUMERIC_BASIS = HERE/'baseline32k-TP4-real-projection-operation-closed-readout-v2.json'
NATIVE_KERNEL = ROOT/'benchmarks/results/training_perf/unsloth-large-package-source-v1/unsloth/kernels/int4_packed.py'
NATIVE_MODEL = ROOT/'benchmarks/results/training_perf/unsloth-large-package-source-v1/unsloth/models/compressed_tensors_int4.py'
ROUTE7_READOUT = HERE/'baseline32k-TP4-current-fabric-closed-readout-v7.json'
ROUTE7_JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-TP4-current-fabric-controlled-v7'
DIRECT_GUARD_SHA = 'f22f7abfc1a66a6df6b2b124dac473f74b19fb85e817dba0ae1deb89b0c8a159'
DIRECT_PARENT_SHA = 'ccbbe59d8d9f7a7ce371b57f6e4b7efe2227a9940d18707e89a1d1a6168d0920'
ROUTE7_READOUT_SHA = '9048899caf0a71278a01a1b88db7b753a6a5f897694ae57cd03db763ebdf3708'
NUMERIC_BASIS_SHA = '325648780bfbba69d534438046c80f3d4c737f9ea4d5fb7239fca1c8207857e9'
WORKER_SHA = '8fd60ce99918920c75d7e99760777d407b6a8c845d798a9beae8363a493af0ac'
SHAPE_HELPER_SHA = '9f247c0d42721911a79220630459b26802d875d29e725aa43904a92a09d356f2'
PREP_SHA = '38c97891f06bb735ba959ba8633756581a76e8a0e34784790af57a9f5a844a63'
ORIGINAL_SHA = 'cc11e28bd751adc8813732567bef29a8cda6cf745ca3fcee68a23a07ce956c8d'
PHYSICAL = [2, 3, 4, 5]
UUIDS = ['GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7', 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']
LABEL = 'baseline32k-TP4-whole-MLP-operation-v1'
RESERVED = PHYSICAL
RESERVED_UUIDS = UUIDS
DIRECT_ENV = {'NCCL_P2P_LEVEL':'PHB','NCCL_SHM_DISABLE':'1'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def queue_and_lease_gate(output, admission, admission_path):
    job = output.parent
    assert output.name == 'worker' and job.name == admission['queue_label'] == LABEL
    until = time.monotonic()+5
    while not (job/'launch.json').exists() and time.monotonic() < until:
        time.sleep(.02)
    raw = (job/'job.json').read_bytes()
    queued = json.loads(raw)
    launch = json.loads((job/'launch.json').read_text())
    assert launch['pid'] == os.getpid() and launch['job_sha256'] == hashlib.sha256(raw).hexdigest()
    assert queued['kind'] == 'diagnostic' and queued['gpus'] == RESERVED
    assert queued['timeout_seconds'] == 240 and queued['cpu_threads'] == 4 and queued['max_ram_gib'] == 24
    assert queued['max_gpu_memory_mib'] == {str(gpu):16384 for gpu in PHYSICAL}
    assert launch['source_sha256'] == queued['source_sha256']
    assert queued['source_sha256'][str(admission_path)] == sha(admission_path)
    assert all(queued['source_sha256'][path] == digest for path, digest in admission['source_sha256'].items())
    assert launch['uuids'] == RESERVED_UUIDS and launch['boot_id'] == admission['boot_id']
    assert set(os.sched_getaffinity(0)) == set(launch['cores']) and len(launch['cores']) == 4 and len(set(launch['cores'])) == 4 and all(0 <= core <= 25 for core in launch['cores'])
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(RESERVED_UUIDS)
    lab = ROOT/'grpo_workstation_lab/orchestration'
    paths = {str(lab/'lease.lock'): 'READ', **{str(lab/'gpu-leases'/(uuid+'.lock')): 'WRITE' for uuid in RESERVED_UUIDS}}
    descriptors = {path: [] for path in paths}
    for entry in Path('/proc/self/fd').iterdir():
        try:
            target = os.readlink(entry)
        except FileNotFoundError:
            continue
        if target in descriptors:
            descriptors[target].append(int(entry.name))
    assert all(len(values) == 1 for values in descriptors.values())
    helper = load(LEASE_WORKER)
    leases = {path: helper.held_fd(values[0], path, paths[path]) for path, values in descriptors.items()}
    return dict(actual_queue_PID=os.getpid(), job_sha256=launch['job_sha256'], owned_lease_FDs=leases, CPU_ids=launch['cores'])


def consumer_command(runtime, durable, plan_path, plan_sha, cores):
    command = ['docker', 'create', '--name', 'gemma-swe-'+LABEL, '--label', 'gemma-swe.unsloth-owner='+LABEL,
        '--pull', 'never', '--runtime', 'runc', '--gpus', '"device='+','.join(UUIDS)+'"', '--network', 'none', '--read-only',
        '--memory', '24g', '--memory-swap', '24g', '--cpuset-cpus', ','.join(map(str, sorted(cores))),
        '--cpus', '4', '--pids-limit', '256', '--cap-drop', 'ALL', '--cap-add', 'DAC_READ_SEARCH',
        '--group-add', str(os.getgid()), '--security-opt', 'no-new-privileges', '--log-driver', 'none',
        '--tmpfs', '/tmp:size=134217728,exec,nosuid,nodev']
    for source, target, readonly in ((runtime.SNAPSHOT, '/env', True), (durable, '/output', False),
        (WORKER, '/input/probe.py', True), (ORIGINAL, '/input/original-packed-operation-v1.py', True),
        (SHAPE_HELPER,'/input/shape-helper.py',True),(MODEL_CONFIG,'/input/model-config.json',True),
        (DIRECT_GUARD,'/input/direct-only-guard.py',True),(NUMERIC_BASIS,'/input/qualified-single-GPU-readout.json',True),
        (NATIVE_KERNEL,'/input/native-int4-kernels.py',True),(NATIVE_MODEL,'/input/native-int4-model.py',True),
        (plan_path, '/input/plan.json', True)):
        command += ['--mount', 'type=bind,source='+str(source)+',target='+target+(',readonly' if readonly else '')]
    environment = dict(CUDA_VISIBLE_DEVICES=','.join(UUIDS), NVIDIA_VISIBLE_DEVICES=','.join(UUIDS),
        NVIDIA_DRIVER_CAPABILITIES='compute,utility', NCCL_P2P_LEVEL='PHB', NCCL_SHM_DISABLE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,GRAPH,P2P',
        NCCL_DEBUG_FILE='/output/probe/nccl.%h.%p.log', BASELINE32K_FABRIC_PLAN_SHA256=plan_sha,
        TORCH_NCCL_ASYNC_ERROR_HANDLING='1', XDG_CACHE_HOME='/tmp/cache', TRITON_CACHE_DIR='/tmp/triton', TMPDIR='/tmp')
    for key, value in environment.items(): command += ['-e', key+'='+value]
    return command+['--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=5s', '180s',
        '/env/venv/bin/python', '-B', '-m', 'torch.distributed.run', '--rdzv-backend=static', '--master-addr=127.0.0.1', '--master-port=29500', '--nnodes=1', '--nproc-per-node=4',
        '--', '/input/probe.py', '--run', '--plan', '/input/plan.json', '--output', '/output/probe',
        '--original','/input/original-packed-operation-v1.py','--native-kernel','/input/native-int4-kernels.py',
        '--native-model','/input/native-int4-model.py','--basis','/input/qualified-single-GPU-readout.json',
        '--direct-guard','/input/direct-only-guard.py','--shape-helper','/input/shape-helper.py','--model-config','/input/model-config.json']


def inspect_consumer(actual, cid, runtime, durable, plan_path, cores):
    assert actual['Id'] == cid and actual['Image'] == IMAGE
    assert actual['Config']['Labels']['gemma-swe.unsloth-owner'] == LABEL
    environment = dict(item.split('=',1) for item in actual['Config']['Env'])
    assert all(environment.get(key) == value for key,value in DIRECT_ENV.items())
    assert not any(key in environment for key in ('NCCL_IGNORE_DISABLED_P2P','NCCL_P2P_DISABLE','NCCL_P2P_DIRECT_DISABLE','NCCL_ALGO','NCCL_PROTO'))
    host = actual['HostConfig']
    assert host['ReadonlyRootfs'] and host['Memory'] == host['MemorySwap'] == 24*2**30
    assert host['NetworkMode'] == 'none' and host['NanoCpus'] == 4*10**9 and host['PidsLimit'] == 256
    assert host['CpusetCpus'] == ','.join(map(str, sorted(cores)))
    assert len(host['DeviceRequests']) == 1 and host['DeviceRequests'][0]['DeviceIDs'] == UUIDS
    options = set(host['Tmpfs']['/tmp'].split(','))
    assert {'size=134217728', 'exec', 'nosuid', 'nodev'} <= options and 'noexec' not in options
    mounts = {item['Destination']: item for item in actual['Mounts']}
    expected = { '/env': (runtime.SNAPSHOT, False), '/output': (durable, True),
        '/input/probe.py': (WORKER, False), '/input/original-packed-operation-v1.py': (ORIGINAL, False),
        '/input/shape-helper.py': (SHAPE_HELPER, False), '/input/model-config.json':(MODEL_CONFIG,False),
        '/input/direct-only-guard.py':(DIRECT_GUARD,False),'/input/qualified-single-GPU-readout.json':(NUMERIC_BASIS,False),
        '/input/native-int4-kernels.py':(NATIVE_KERNEL,False),'/input/native-int4-model.py':(NATIVE_MODEL,False),
        '/input/plan.json': (plan_path, False)}
    assert all(mounts[target]['Source'] == str(source) and mounts[target]['RW'] is writable
        for target, (source, writable) in expected.items())
    return dict(actual_HostConfig_Tmpfs=host['Tmpfs'], actual_Mounts=actual['Mounts'],
        guest_proc_mount_flags=None, scope='Executable private tmpfs configuration; actual DSO loading remains an outcome gate.')


def assess_ranks(ranks,boot):
    assert sha(WORKER) == WORKER_SHA
    return load(WORKER).assess_ranks(ranks,boot)


def prior_direct_basis(admission):
    paths=[ROUTE7_READOUT,DIRECT_PARENT,DIRECT_GUARD,*[ROUTE7_JOB/name for name in ('receipt.json','job.json','launch.json','worker/controller.json')]]
    for path in paths:assert admission['source_sha256'][str(path)]==sha(path)
    assert sha(ROUTE7_READOUT)==ROUTE7_READOUT_SHA and sha(DIRECT_PARENT)==DIRECT_PARENT_SHA and sha(DIRECT_GUARD)==DIRECT_GUARD_SHA
    readout=json.loads(ROUTE7_READOUT.read_text());control=json.loads((ROUTE7_JOB/'worker/controller.json').read_text())
    receipt=json.loads((ROUTE7_JOB/'receipt.json').read_text())
    assert readout['closed'] is True and readout['passed'] is True and readout['owned_consumer_removed'] is True
    assert readout['root_actual_source_launch_receipt_joins_passed'] is True and readout['observed_ring_direct_GPU_transport_qualified'] is True and readout['observed_host_staging'] is False
    assert readout['boot_id']==admission['boot_id'] and readout['physical_GPUs']==PHYSICAL and readout['UUIDs']==UUIDS
    assert readout['direct_route_environment']==DIRECT_ENV and readout['NCCL_version']==[2,29,7]
    assert control['closed'] is True and control['passed'] is True and control['owned_consumer_removed'] is True
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['label']=='baseline32k-TP4-current-fabric-controlled-v7'
    base=load(DIRECT_PARENT);assert base.assess_ranks(control['rank_results'],admission['boot_id'])
    return dict(readout_sha256=ROUTE7_READOUT_SHA,closed_parent_sha256=sha(ROUTE7_JOB/'worker/controller.json'),
        scope='Prior current-group direct ring qualification; new communicator re-gated before and after payload. No all12peer/wire bandwidth promotion.')


def root_intent_gate(admission, now):
    # A queued authorization may wait behind a controlled run. Every resource,
    # source and owner gate still runs after acquiring all five actual lease FDs.
    assert admission['queued_root_intent'] is True
    assert admission['reserved_GPUs'] == RESERVED and admission['reserved_GPU_UUIDs'] == RESERVED_UUIDS
    issued, expires = admission['issued_unix'], admission['expires_unix']
    assert all(math.isfinite(value) for value in (issued, expires, now))
    assert 0 <= now-issued <= 10800 and now < expires <= issued+10800


def run(output, admission_path):
    began = time.monotonic()
    def call(arguments, seconds=5):
        remaining = 210-(time.monotonic()-began)
        assert remaining > .1, 'Parent 210-second soft bound exhausted'
        return subprocess.check_output(arguments, text=True, timeout=min(seconds, remaining))
    admission = json.loads(admission_path.read_text())
    assert admission['root_authorized_once'] and admission['source_review_passed'] and admission['dispatch_allowed']
    assert admission['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert admission['physical_GPUs'] == PHYSICAL and admission['GPU_UUIDs'] == UUIDS and admission['excluded_GPU'] == 6
    assert (admission['consumer_seconds'], admission['parent_seconds'], admission['queue_seconds']) == (180,210,240)
    assert admission['diagnostic_only'] and admission['no_model'] and admission['no_CPU_tensor_transport']
    assert admission['direct_route_environment'] == DIRECT_ENV and admission['direct_route_required_before_large_payload'] is True
    root_intent_gate(admission, time.time())
    assert admission['synthetic_only'] and admission['manual_VJP_operation_only']
    prior_transport=prior_direct_basis(admission)
    for path, digest in admission['source_sha256'].items(): assert sha(path) == digest, path
    for path, digest in ((WORKER, WORKER_SHA), (PREP, PREP_SHA), (ORIGINAL, ORIGINAL_SHA), (SHAPE_HELPER,SHAPE_HELPER_SHA),(MODEL_CONFIG,'b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'),(DIRECT_GUARD,DIRECT_GUARD_SHA),(DIRECT_PARENT,DIRECT_PARENT_SHA),
        (NUMERIC_BASIS,NUMERIC_BASIS_SHA),(NATIVE_KERNEL,'3a01b7d048ffae27b295ee8c316d5084165a5e3f370ff73f649be20692b4cc19'),
        (NATIVE_MODEL,'406b7f1dfd3fc3457c0f64ffa291690c371b2e4092635a5b89160659fc6c2f13'),
        (COPY_PARENT, sha(COPY_PARENT)), (LEASE_WORKER, sha(LEASE_WORKER)), (Path(__file__).resolve(),sha(__file__))):
        assert admission['source_sha256'][str(path)] == digest and sha(path) == digest
    ingress = queue_and_lease_gate(output, admission, admission_path)
    runtime = load(COPY_PARENT)
    before_create = runtime.verify_copy_runtime(admission)
    gpus = XML.fromstring(call(['nvidia-smi', '--id='+','.join(RESERVED_UUIDS), '-q', '-x'])).findall('gpu')
    assert [gpu.findtext('uuid') for gpu in gpus] == RESERVED_UUIDS
    owners = {gpu.findtext('uuid'): [dict(pid=p.findtext('pid'), type=p.findtext('type'))
        for p in gpu.findall('processes/process_info')] for gpu in gpus}
    assert all(owner['type'] == 'G' for values in owners.values() for owner in values), 'Existing compute owner'
    assert all(int(gpu.findtext('fb_memory_usage/free').split()[0]) >= 16384+512 for gpu in gpus), 'VRAM cap plus headroom unavailable'
    assert json.loads((ROOT/'grpo_workstation_lab/orchestration/state.json').read_text())['active_lab_jobs'] == []
    storage_path = HERE/'baseline32k-new-output-NVMe-resource-v1.json'
    storage = json.loads(storage_path.read_text()); value = BASE.stat()
    assert BASE.resolve() == BASE and not BASE.is_symlink()
    assert (value.st_uid, value.st_gid, value.st_mode & 0o777, value.st_dev) == (1000,1000,0o770,storage['storage_device'])
    assert admission['source_sha256'][str(storage_path)] == sha(storage_path)
    space = os.statvfs(BASE)
    assert space.f_bavail*space.f_frsize >= 8*2**30+32*2**20
    durable = BASE/LABEL
    assert not durable.exists() and not output.exists() and not output.is_symlink()
    durable.mkdir(mode=0o770); durable.chmod(0o770); output.symlink_to(durable, target_is_directory=True)
    record = dict(schema='baseline32k_TP4_whole_MLP_operation_controller_v1', passed=False, closed=False,
        started_UTC=datetime.now(timezone.utc).isoformat(), ingress=ingress, previous_GPU_owners=owners,
        copied_runtime_before_create=before_create, prior_direct_transport=prior_transport, transport_qualified=None,
        scope='Actual5376/21504 whole GELU-tanh MLP; packed/r32 native and manual TP adjoints. Sharded intermediates and merged dX; diagnostic timing/capacity only, no full model/optimizer/quality/MFU claim.')
    cid = process = None
    try:
        issued = time.time()
        plan={**{key:admission[key] for key in ('root_authorized_once','source_review_passed','dispatch_allowed',
            'boot_id','physical_GPUs','GPU_UUIDs','excluded_GPU','consumer_seconds','parent_seconds','queue_seconds',
            'synthetic_only','manual_VJP_operation_only')},'issued_unix':issued,'expires_unix':issued+260,
            'CPU_ids':ingress['CPU_ids'],'worker_sha256':WORKER_SHA,
            'qualified_single_GPU_readout_sha256':NUMERIC_BASIS_SHA,'direct_guard_sha256':DIRECT_GUARD_SHA}
        plan_path = durable/'packed-plan.json'
        with plan_path.open('x') as stream: stream.write(json.dumps(plan,indent=2)+'\n')
        record['packed_plan_sha256'] = sha(plan_path)
        command = consumer_command(runtime,durable,plan_path,record['packed_plan_sha256'],ingress['CPU_ids'])
        record['command'] = command
        cid = call(command,10).strip()
        actual = json.loads(call(['docker','inspect',cid]))[0]
        record['private_tmpfs'] = inspect_consumer(actual,cid,runtime,durable,plan_path,ingress['CPU_ids'])
        record['copied_runtime_before_start'] = runtime.verify_copy_runtime(admission)
        record['owned_container_id'] = cid
        with (durable/'consumer.log').open('xb') as log:
            process = subprocess.Popen(['docker','start','-a',cid],stdout=log,stderr=subprocess.STDOUT)
            while process.poll() is None:
                assert time.monotonic()-began < 195, 'Parent cleanup reserve'
                assert runtime.footprint(durable) <= 31*2**20, 'Retained-output cap'
                time.sleep(.1)
        ranks = [json.loads((durable/'probe'/('rank'+str(rank)+'.json')).read_text())
            if (durable/'probe'/('rank'+str(rank)+'.json')).exists() else None for rank in range(4)]
        record.update(exit_code=process.returncode, rank_results=ranks)
        record['passed'] = process.returncode == 0 and assess_ranks(ranks,admission['boot_id'])
    except BaseException as error:
        record['error'] = type(error).__name__+': '+str(error)[:4096]
    finally:
        if cid is not None:
            try:
                actual = json.loads(call(['docker','inspect',cid]))[0]
                assert actual['Id'] == cid and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == LABEL
                call(['docker','stop','-t','5',cid],7)
                if process is not None: process.wait(timeout=max(.1,min(1,210-(time.monotonic()-began))))
                call(['docker','rm',cid],3)
                record['owned_consumer_removed'] = True
            except BaseException as error:
                record.update(passed=False,cleanup_error=type(error).__name__+': '+str(error)[:2048])
        record.update(closed=True,seconds=time.monotonic()-began,finished_UTC=datetime.now(timezone.utc).isoformat())
        if runtime.footprint(durable) > 32*2**20: record.update(passed=False,output_cap_exceeded=True)
        serialized = json.dumps(record,indent=2)+'\n'
        assert len(serialized.encode()) <= 2**20, 'Controller receipt reserve'
        (durable/'controller.json').write_text(serialized)
    print(json.dumps(dict(passed=record['passed'],output=str(output))))
    return 0 if record['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--admission', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None and args.admission is not None
        raise SystemExit(run(args.output, args.admission.resolve()))
    print('{"default_off":true,"GPU_Docker_calls":0}')
