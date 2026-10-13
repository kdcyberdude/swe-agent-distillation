"""Default-off queue-owned exact B2 D512 synthetic-mask forward capacity screen."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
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
WORKER = HERE/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-worker-v1.py'
CANDIDATE = HERE/'baseline32k-D512-online-GQA-prefill-candidate-v2.py'
SHORT_WORKER = HERE/'baseline32k-D512-online-GQA-prefill-operation-worker-v2.py'
SHORT_BASIS = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-D512-online-GQA-prefill-operation-GPU0-v2/worker/probe/result.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def queue_and_lease_gate(output, admission, admission_path):
    job = output.parent
    assert output.name == 'worker' and job.name == admission['queue_label']
    until = time.monotonic()+5
    while not (job/'launch.json').exists() and time.monotonic() < until:
        time.sleep(.02)
    raw = (job/'job.json').read_bytes()
    queued = json.loads(raw)
    launch = json.loads((job/'launch.json').read_text())
    assert launch['pid'] == os.getpid() and launch['job_sha256'] == hashlib.sha256(raw).hexdigest()
    assert queued['kind'] == 'diagnostic' and queued['gpus'] == [admission['GPU_index']]
    assert queued['timeout_seconds'] == 180 and queued['cpu_threads'] == 2 and queued['max_ram_gib'] == 8
    assert queued['max_gpu_memory_mib'] == {'4': 12288}, 'Exact added-board-memory cap'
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


def run(output, admission_path):
    began = time.monotonic()
    admission = json.loads(admission_path.read_text())
    assert admission['root_authorized_once'] and admission['source_review_passed']
    assert admission['GPU_index'] == 4 and admission['GPU_UUID'] == 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c' and admission['expected_sm'] == '8.9'
    assert admission['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for path, digest in admission['source_sha256'].items():
        assert sha(path) == digest, path
    ingress = queue_and_lease_gate(output, admission, admission_path)
    runtime = load(COPY_PARENT)
    before_create = runtime.verify_copy_runtime(admission)
    uuid = admission['GPU_UUID']
    gpu = XML.fromstring(subprocess.check_output(['nvidia-smi', '--id='+uuid, '-q', '-x'], text=True, timeout=5)).find('gpu')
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
    record = dict(schema='baseline32k_D512_online_GQA_prefill_long_shape_controller_v1', passed=False, closed=False,
                  started_UTC=datetime.now(timezone.utc).isoformat(), ingress=ingress, previous_GPU_owners=owners,
                  copied_runtime_before_create=before_create, comparison_scope='Exact long shape synthetic-mask forward allocation/full-finite/selectedrow agreement only; actual model/BW/MFU/isolated speed unknown.')
    cid = None
    process = None
    try:
        command = ['docker', 'create', '--name', 'gemma-swe-'+owner, '--label', 'gemma-swe.unsloth-owner='+owner,
            '--pull', 'never', '--runtime', 'runc', '--gpus', '"device='+uuid+'"', '--network', 'none', '--read-only',
            '--memory', '8g', '--memory-swap', '8g', '--cpuset-cpus', ','.join(map(str, sorted(os.sched_getaffinity(0)))),
            '--cpus', '2', '--pids-limit', '256', '--cap-drop', 'ALL', '--cap-add', 'DAC_READ_SEARCH',
            '--group-add', str(os.getgid()), '--security-opt', 'no-new-privileges', '--log-driver', 'none',
            '--tmpfs', '/tmp:size=134217728,exec,nosuid,nodev', '--mount', 'type=bind,source='+str(runtime.SNAPSHOT)+',target=/env,readonly',
            '--mount', 'type=bind,source='+str(durable)+',target=/output',
            '--mount', 'type=bind,source='+str(WORKER)+',target=/input/probe.py,readonly',
            '--mount', 'type=bind,source='+str(CANDIDATE)+',target=/input/online-prefill.py,readonly',
            '--mount', 'type=bind,source='+str(SHORT_WORKER)+',target=/input/short-worker.py,readonly',
            '--mount', 'type=bind,source='+str(SHORT_BASIS)+',target=/input/short-qualification.json,readonly',
            '-e', 'CUDA_VISIBLE_DEVICES='+uuid, '-e', 'NVIDIA_VISIBLE_DEVICES='+uuid,
            '-e', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility', '-e', 'PYTHONDONTWRITEBYTECODE=1',
            '-e', 'XDG_CACHE_HOME=/tmp/cache', '-e', 'TRITON_CACHE_DIR=/tmp/triton', '-e', 'TMPDIR=/tmp', '--entrypoint', '/usr/bin/timeout', IMAGE,
            '--signal=TERM', '--kill-after=10s', '120s', '/env/venv/bin/python', '-B', '/input/probe.py', '--run',
            '--output', '/output/probe', '--expected-uuid', uuid, '--expected-sm', admission['expected_sm']]
        record['command'] = command
        cid = subprocess.check_output(command, text=True, timeout=10).strip()
        actual = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=5))[0]
        assert actual['Id'] == cid and actual['Image'] == IMAGE and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == owner
        assert actual['HostConfig']['ReadonlyRootfs'] and actual['HostConfig']['Memory'] == 8*2**30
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
        with (durable/'consumer.log').open('xb') as log:
            process = subprocess.Popen(['docker', 'start', '-a', cid], stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                assert time.monotonic()-began < 160, 'Root parent soft bound'
                assert runtime.footprint(durable) <= 32*2**20, 'Preset retained-output cap'
                time.sleep(.1)
        result = json.loads((durable/'probe/result.json').read_text())
        checker = load(WORKER)
        assert result['source_sha256'] == sha(WORKER) and result['candidate_source_sha256'] == sha(CANDIDATE)
        assert result['short_worker_source_sha256'] == checker.SHORT_WORKER_SHA and result['short_basis_sha256'] == sha(SHORT_BASIS)
        record.update(exit_code=process.returncode, passed=process.returncode == 0 and result['passed'] and checker.qualify_result(result))
    except BaseException as error:
        record['error'] = type(error).__name__+': '+str(error)[:4096]
    finally:
        if cid is not None:
            try:
                actual = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=5))[0]
                assert actual['Id'] == cid and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == owner
                subprocess.run(['docker', 'stop', '-t', '5', cid], capture_output=True, timeout=10, check=True)
                if process is not None:
                    process.wait(timeout=3)
                subprocess.run(['docker', 'rm', cid], capture_output=True, timeout=5, check=True)
                record['owned_consumer_removed'] = True
            except BaseException as error:
                record.update(passed=False, cleanup_error=type(error).__name__+': '+str(error)[:2048])
        record.update(closed=True, seconds=time.monotonic()-began, finished_UTC=datetime.now(timezone.utc).isoformat())
        (durable/'controller.json').write_text(json.dumps(record, indent=2)+'\n')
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
