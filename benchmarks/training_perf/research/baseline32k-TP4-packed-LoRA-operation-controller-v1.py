"""Default-off native packed/r32 synthetic one-GPU sharding numerical admission."""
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
WORKER = HERE/'baseline32k-TP4-packed-LoRA-operation-worker-v1.py'
PREP = HERE/'baseline32k-TP4-packed-LoRA-operation-PREP-v1.json'
NATIVE_KERNEL = ROOT/'benchmarks/results/training_perf/unsloth-large-package-source-v1/unsloth/kernels/int4_packed.py'
NATIVE_MODEL = ROOT/'benchmarks/results/training_perf/unsloth-large-package-source-v1/unsloth/models/compressed_tensors_int4.py'
WORKER_SHA = 'cc11e28bd751adc8813732567bef29a8cda6cf745ca3fcee68a23a07ce956c8d'
PREP_SHA = '5073a20d177688da13ef9ac19a2e50c18305c37a6a417062385359a8dbc68501'
KERNEL_SHA = '3a01b7d048ffae27b295ee8c316d5084165a5e3f370ff73f649be20692b4cc19'
MODEL_SHA = '406b7f1dfd3fc3457c0f64ffa291690c371b2e4092635a5b89160659fc6c2f13'
LABEL = 'baseline32k-TP4-packed-LoRA-operation-GPU3-v1'
UUID = 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7'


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
    assert queued['kind'] == 'diagnostic' and queued['gpus'] == [admission['GPU_index']]
    assert queued['timeout_seconds'] == 120 and queued['cpu_threads'] == 2 and queued['max_ram_gib'] == 8
    assert queued['max_gpu_memory_mib'] == {'3': 3072}
    assert launch['source_sha256'] == queued['source_sha256']
    assert queued['source_sha256'][str(admission_path)] == sha(admission_path)
    assert all(queued['source_sha256'][path] == digest for path, digest in admission['source_sha256'].items())
    assert launch['uuids'] == [admission['GPU_UUID']] and launch['boot_id'] == admission['boot_id']
    assert set(os.sched_getaffinity(0)) == set(launch['cores']) and len(launch['cores']) == 2
    assert os.environ['CUDA_VISIBLE_DEVICES'] == admission['GPU_UUID']
    lab = ROOT/'grpo_workstation_lab/orchestration'
    paths = {str(lab/'lease.lock'): 'READ', str(lab/'gpu-leases'/(admission['GPU_UUID']+'.lock')): 'WRITE'}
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


def assess_result(value):
    assert value['closed'] is True and value['passed'] is True and value['worker_sha256'] == WORKER_SHA
    assert value['canonical_view_reconstruction_exact'] is True and value['TF32'] is False
    assert value['GPU_UUID'].removeprefix('GPU-').lower() == UUID.removeprefix('GPU-').lower() and value['SM'] == [8,9]
    assert value['native_layout_request'] == 'tinygemm' and value['peak_cuda_allocated_bytes'] <= 2*2**30
    assert len(value['representation']) == 9 and len(value['cases']) == 6
    expected = [('native',0,[512,512])]+[('column',i,[128,512]) for i in range(4)]+[('row',i,[512,128]) for i in range(4)]
    for item,(style,shard,shape) in zip(value['representation'],expected):
        assert item['style'] == style and item['shard'] == shard and item['shape'] == shape
        assert item['layout'] == 'tinygemm' and item['exact_BF16_decode'] is True and item['training'] is True
    limits = {'native':{'Y':.005,'dX':.01,'dA':.01,'dB':.01},'column':{'Y':.005,'dX':.01,'dA':.01,'dB':.01},'row':{'Y':.02,'dX':.02,'dA':.02,'dB':.02}}
    assert value['tolerances'] == limits
    for case,(M,zero) in zip(value['cases'],[(M,z) for M in (1,17,128) for z in (False,True)]):
        assert case['M'] == M and case['zero_B'] is zero and case['passed'] is True
        assert set(case['results']) == set(limits)
        for style,result in case['results'].items():
            assert result['passed'] is True and result['zero_B_A_gradient_exact'] is True and result['B_gradient_nonzero'] is True
            assert math.isfinite(result['norm_relative_error']) and 0 <= result['norm_relative_error'] <= .02
            assert math.isfinite(result['logical_parameter_gradient_norm_once']) and result['logical_parameter_gradient_norm_once'] > 0
            assert set(result['metrics']) == set(limits[style])
            for name,metric in result['metrics'].items():
                assert metric['passed'] is True and metric['finite'] is True and metric['limit'] == limits[style][name]
                assert math.isfinite(metric['relative_L2']) and 0 <= metric['relative_L2'] <= metric['limit']
                assert metric['coordinate_outliers'] == 0 and math.isfinite(metric['max_normalized_error']) and 0 <= metric['max_normalized_error'] <= 1
    return True


def run(output, admission_path):
    began = time.monotonic()
    def remaining(seconds):
        available = 110-(time.monotonic()-began)
        assert available > .1, '110-second parent soft bound exhausted'
        return min(seconds,available)
    admission = json.loads(admission_path.read_text())
    assert admission['root_authorized_once'] and admission['source_review_passed'] and admission['dispatch_allowed']
    assert admission['GPU_index'] == 3 and admission['GPU_UUID'] == UUID and admission['expected_sm'] == '8.9'
    assert (admission['consumer_seconds'],admission['parent_seconds'],admission['queue_seconds']) == (90,110,120)
    assert admission['synthetic_only'] and admission['single_GPU_emulation']
    assert 0 <= time.time()-admission['issued_unix'] <= 90 and time.time() < admission['expires_unix']
    assert admission['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for path, digest in admission['source_sha256'].items():
        assert sha(path) == digest, path
    for path,digest in ((WORKER,WORKER_SHA),(PREP,PREP_SHA),(NATIVE_KERNEL,KERNEL_SHA),(NATIVE_MODEL,MODEL_SHA),
        (COPY_PARENT,sha(COPY_PARENT)),(LEASE_WORKER,sha(LEASE_WORKER)),(Path(__file__).resolve(),sha(__file__))):
        assert admission['source_sha256'][str(path)] == digest and sha(path) == digest
    ingress = queue_and_lease_gate(output, admission, admission_path)
    runtime = load(COPY_PARENT)
    before_create = runtime.verify_copy_runtime(admission)
    uuid = admission['GPU_UUID']
    gpu = XML.fromstring(subprocess.check_output(['nvidia-smi', '--id='+uuid, '-q', '-x'], text=True, timeout=remaining(5))).find('gpu')
    assert gpu is not None and gpu.findtext('uuid') == uuid
    owners = [dict(pid=p.findtext('pid'), type=p.findtext('type')) for p in gpu.findall('processes/process_info')]
    assert all(owner['type'] == 'G' for owner in owners), 'An existing compute owner is not available'
    assert json.loads((ROOT/'grpo_workstation_lab/orchestration/state.json').read_text())['active_lab_jobs'] == []
    storage_path = HERE/'baseline32k-new-output-NVMe-resource-v1.json'
    storage = json.loads(storage_path.read_text())
    value = BASE.stat()
    assert BASE.resolve() == BASE and not BASE.is_symlink()
    assert (value.st_uid, value.st_gid, value.st_mode & 0o777, value.st_dev) == (1000, 1000, 0o770, storage['storage_device'])
    space = os.statvfs(BASE)
    assert space.f_bavail*space.f_frsize >= 8*2**30
    durable = BASE/admission['queue_label']
    assert not durable.exists() and not output.exists() and not output.is_symlink()
    durable.mkdir(mode=0o770)
    durable.chmod(0o770)
    output.symlink_to(durable, target_is_directory=True)
    owner = admission['queue_label']
    record = dict(schema='baseline32k_TP4_packed_LoRA_operation_controller_v1', passed=False, closed=False,
                  started_UTC=datetime.now(timezone.utc).isoformat(), ingress=ingress, previous_GPU_owners=owners,
                  copied_runtime_before_create=before_create, comparison_scope='Operation numerics only; concurrent diagnostics do not qualify isolated performance.')
    cid = None
    process = None
    try:
        issued = time.time()
        plan = dict(root_authorized_once=True,source_review_passed=True,dispatch_allowed=True,worker_sha256=WORKER_SHA,
            consumer_seconds=90,synthetic_only=True,single_GPU_emulation=True,boot_id=admission['boot_id'],
            issued_unix=issued,expires_unix=issued+140,GPU_UUID=uuid,SM=[8,9],CPU_ids=ingress['CPU_ids'])
        plan_path = durable/'operation-plan.json'
        with plan_path.open('x') as stream: stream.write(json.dumps(plan,indent=2)+'\n')
        record['child_plan_sha256'] = sha(plan_path)
        command = ['docker', 'create', '--name', 'gemma-swe-'+owner, '--label', 'gemma-swe.unsloth-owner='+owner,
            '--pull', 'never', '--runtime', 'runc', '--gpus', '"device='+uuid+'"', '--network', 'none', '--read-only',
            '--memory', '8g', '--memory-swap', '8g', '--cpuset-cpus', ','.join(map(str, sorted(os.sched_getaffinity(0)))),
            '--cpus', '2', '--pids-limit', '256', '--cap-drop', 'ALL', '--cap-add', 'DAC_READ_SEARCH',
            '--group-add', str(os.getgid()), '--security-opt', 'no-new-privileges', '--log-driver', 'none',
            '--tmpfs', '/tmp:size=134217728,exec,nosuid,nodev', '--mount', 'type=bind,source='+str(runtime.SNAPSHOT)+',target=/env,readonly',
            '--mount', 'type=bind,source='+str(durable)+',target=/output',
            '--mount', 'type=bind,source='+str(WORKER)+',target=/input/probe.py,readonly',
            '--mount', 'type=bind,source='+str(NATIVE_KERNEL)+',target=/input/native-int4-kernels.py,readonly',
            '--mount', 'type=bind,source='+str(NATIVE_MODEL)+',target=/input/native-int4-model.py,readonly',
            '--mount', 'type=bind,source='+str(plan_path)+',target=/input/plan.json,readonly',
            '-e', 'CUDA_VISIBLE_DEVICES='+uuid, '-e', 'NVIDIA_VISIBLE_DEVICES='+uuid,
            '-e', 'OMP_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
            '-e', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility', '-e', 'PYTHONDONTWRITEBYTECODE=1',
            '-e', 'XDG_CACHE_HOME=/tmp/cache', '-e', 'TRITON_CACHE_DIR=/tmp/triton', '-e', 'TMPDIR=/tmp', '--entrypoint', '/usr/bin/timeout', IMAGE,
            '--signal=TERM', '--kill-after=5s', '90s', '/env/venv/bin/python', '-B', '/input/probe.py', '--run',
            '--output', '/output/probe', '--plan', '/input/plan.json',
            '--native-kernel', '/input/native-int4-kernels.py', '--native-model', '/input/native-int4-model.py']
        record['command'] = command
        cid = subprocess.check_output(command, text=True, timeout=remaining(10)).strip()
        actual = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=remaining(5)))[0]
        assert actual['Id'] == cid and actual['Image'] == IMAGE and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == owner
        assert actual['HostConfig']['ReadonlyRootfs'] and actual['HostConfig']['Memory'] == actual['HostConfig']['MemorySwap'] == 8*2**30
        assert actual['HostConfig']['NetworkMode'] == 'none' and actual['HostConfig']['NanoCpus'] == 2*10**9
        assert actual['HostConfig']['CpusetCpus'] == ','.join(map(str,sorted(ingress['CPU_ids'])))
        mounts = {item['Destination']:item for item in actual['Mounts']}
        for target,source in (('/env',runtime.SNAPSHOT),('/input/probe.py',WORKER),('/input/native-int4-kernels.py',NATIVE_KERNEL),
            ('/input/native-int4-model.py',NATIVE_MODEL),('/input/plan.json',plan_path)):
            assert mounts[target]['Source'] == str(source) and mounts[target]['RW'] is False
        assert mounts['/output']['Source'] == str(durable) and mounts['/output']['RW'] is True
        assert actual['HostConfig']['DeviceRequests'][0]['DeviceIDs'] == [uuid]
        tmpfs = actual['HostConfig']['Tmpfs']['/tmp']
        options = set(tmpfs.split(','))
        assert {'exec', 'nosuid', 'nodev'} <= options and 'noexec' not in options
        record['private_tmpfs'] = dict(requested='/tmp:size=134217728,exec,nosuid,nodev',
            actual_HostConfig_Tmpfs=actual['HostConfig']['Tmpfs'], actual_Mounts=actual.get('Mounts'),
            guest_proc_mount_flags=None,
            scope='Explicit private executable tmpfs configuration; guest mount flags and actual DSO loading remain outcome gates.')
        record['copied_runtime_before_start'] = runtime.verify_copy_runtime(admission)
        record['owned_container_id'] = cid
        record['board_memory_samples_MiB'] = []
        last_board_poll = -1e10
        with (durable/'consumer.log').open('xb') as log:
            process = subprocess.Popen(['docker', 'start', '-a', cid], stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                assert time.monotonic()-began < 100, 'Root parent bound'
                assert runtime.footprint(durable) <= 31*2**20, 'Preset retained-output cap'
                if time.monotonic()-last_board_poll >= 2:
                    used = int(subprocess.check_output(['nvidia-smi','--id='+uuid,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=remaining(3)).strip())
                    record['board_memory_samples_MiB'].append(dict(seconds=time.monotonic()-began,total_used=used))
                    assert used <= 3072, 'Total-board sampled 3GiB cap'
                    last_board_poll = time.monotonic()
                time.sleep(.1)
        result = json.loads((durable/'probe/result.json').read_text())
        record['operation_result'] = result
        record.update(exit_code=process.returncode, passed=process.returncode == 0 and assess_result(result))
    except BaseException as error:
        record['error'] = type(error).__name__+': '+str(error)[:4096]
    finally:
        if cid is not None:
            try:
                actual = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=remaining(5)))[0]
                assert actual['Id'] == cid and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == owner
                subprocess.run(['docker', 'stop', '-t', '5', cid], capture_output=True, timeout=remaining(10), check=True)
                if process is not None:
                    process.wait(timeout=remaining(3))
                subprocess.run(['docker', 'rm', cid], capture_output=True, timeout=remaining(5), check=True)
                record['owned_consumer_removed'] = True
            except BaseException as error:
                record.update(passed=False, cleanup_error=type(error).__name__+': '+str(error)[:2048])
        record.update(closed=True, seconds=time.monotonic()-began, finished_UTC=datetime.now(timezone.utc).isoformat())
        record['memory_scope'] = dict(queued_added_cap_MiB=3072,sampled_total_board_cap_MiB=3072,
            Torch_peak_acceptance_bytes=2*2**30,unsampled_board_peak_unknown=True)
        if runtime.footprint(durable) > 31*2**20: record.update(passed=False,output_cap_exceeded=True)
        serialized = json.dumps(record,indent=2)+'\n'
        assert len(serialized.encode()) <= 2**20, 'Controller receipt reserve'
        (durable/'controller.json').write_text(serialized)
    print(json.dumps(dict(passed=record['passed'], output=str(output))))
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
