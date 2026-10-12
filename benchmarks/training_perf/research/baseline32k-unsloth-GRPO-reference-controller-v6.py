"""Run the separately admitted stock Unsloth reference; retain durable outputs."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
AP = HERE/'baseline32k-unsloth-GRPO-reference-admitted-v6.json'
KEEPER = 'gemma-swe-unsloth-cpu-baseline103-v1'
NAME = 'gemma-swe-unsloth-grpo-reference-v6'
OWNER = 'baseline32k-unsloth-GRPO-reference-v6'
UUID = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'


def footprint(path):
    return sum(p.stat().st_size for p in path.rglob('*')
               if p.is_file() and not p.is_symlink())


def queue_ingress(output, plan):
    job = output.parent
    assert job.name == OWNER and plan['queue_label'] == OWNER
    until = time.monotonic()+5
    while not (job/'launch.json').exists() and time.monotonic() < until:
        time.sleep(.02)
    raw = (job/'job.json').read_bytes()
    queued = json.loads(raw)
    launch = json.loads((job/'launch.json').read_text())
    assert launch['pid'] == os.getpid() and launch['job_sha256'] == hashlib.sha256(raw).hexdigest()
    assert queued['gpus'] == [2] and queued['timeout_seconds'] == 7200
    assert queued['kind'] == 'diagnostic' and queued['cpu_threads'] == 4
    assert queued['source_sha256'][str(AP)] == hashlib.sha256(AP.read_bytes()).hexdigest()
    assert launch['source_sha256'] == queued['source_sha256'] and launch['uuids'] == plan['GPU_UUIDs']
    lab = ROOT/'grpo_workstation_lab/orchestration'
    expected = [lab/'lease.lock', *[lab/'gpu-leases'/(u+'.lock') for u in sorted(plan['GPU_UUIDs'])]]
    inherited = {}
    for fd in Path('/proc/self/fd').iterdir():
        try:
            target = Path(os.readlink(fd))
        except FileNotFoundError:
            continue
        if target in expected:
            inherited[str(target)] = int(fd.name)
    assert set(inherited) == {str(p) for p in expected}
    for path in expected:
        with path.open('r') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise ValueError('Inherited queue reservation must hold every lock')
    lock_info = {}
    for path in expected:
        fd = inherited[str(path)]
        actual_stat = os.fstat(fd)
        path_stat = path.stat()
        assert (actual_stat.st_dev, actual_stat.st_ino) == (path_stat.st_dev, path_stat.st_ino)
        mode = 'READ' if path == expected[0] else 'WRITE'
        matches = []
        for line in Path('/proc/self/fdinfo/'+str(fd)).read_text().splitlines():
            fields = line.split()
            if len(fields) < 9 or fields[0] != 'lock:' or fields[2:4] != ['FLOCK', 'ADVISORY']:
                continue
            major, minor, inode = fields[6].split(':')
            identity = (int(major, 16), int(minor, 16), int(inode))
            if identity == (os.major(actual_stat.st_dev), os.minor(actual_stat.st_dev), actual_stat.st_ino) and fields[4] == mode and fields[7:9] == ['0', 'EOF']:
                matches.append(dict(mode=mode, broker_pid=int(fields[5]), fd=fd))
        assert len(matches) == 1, 'Inherited descriptor must itself hold the requested lease: '+str(path)
        lock_info[str(path)] = matches[0]
    return dict(job_sha256=launch['job_sha256'], inherited_lease_FDs=inherited,
                actual_launch_pid=launch['pid'], all_requested_locks_held=True,
                requested_lock_count=len(expected), inherited_lease_lock_info=lock_info)


def resume_gate(plan):
    assert plan['worker']['path'] == str(HERE/'baseline32k-unsloth-GRPO-reference-worker-v5.py')
    assert plan['worker']['sha256'] == 'f23a476185c20c7bc6b716ee11e53a1599124f78b729394a1e571283eef39a3e'
    assert plan['source_sha256'][plan['worker']['path']] == plan['worker']['sha256']
    prep = HERE/'baseline32k-unsloth-GRPO-reference-PREP-v5.json'
    assert plan['source_sha256'][str(prep)] == 'b9327dd60e057ebd4c09353b111e2caafb7c29b4d5a460c82248776236ead1f9'
    item = plan['resume_manifest']
    raw = Path(item['path']).read_bytes()
    assert len(raw) <= 2**20 and hashlib.sha256(raw).hexdigest() == item['sha256']
    assert plan['source_sha256'][item['path']] == item['sha256']
    spec = json.loads(raw)
    assert spec['schema'] == 'baseline32k_unsloth_reference_resume_boundary_v1'
    assert spec['boundary_step'] == 33 and spec['checkpoint_label'] == 'final-partial'
    assert spec['boundary_kind'] == 'validated_completed_optimizer_boundary_after_interrupted_generation'
    assert spec['RNG_advanced_by_interrupted_generation'] is True
    assert spec['previous_receipt_sha256'] == 'bc554d0e38eaafa0b70f076aa8c31b0a550217bc7e4c558428cb7f8399a2e5a7'
    mounts = plan['read_only_model_mounts']
    targets = {m['container_path']:m['host_path'] for m in mounts}
    assert len(targets) == len(mounts)
    assert {'/native-model','/official-sidecars','/input/sidecars.json','/input/official-GRPO.py','/input/runtime-gates.json','/input/resume-manifest.json','/input/previous-reference.json','/input/previous-checkpoint','/input/baseline32k-unsloth-GRPO-reference-worker-v4.py','/input/baseline32k-unsloth-GRPO-reference-worker-v3.py'} <= set(targets)
    assert targets['/input/resume-manifest.json'] == item['path']
    assert targets['/input/baseline32k-unsloth-GRPO-reference-worker-v4.py'] == str(HERE/'baseline32k-unsloth-GRPO-reference-worker-v4.py')
    assert targets['/input/baseline32k-unsloth-GRPO-reference-worker-v3.py'] == str(HERE/'baseline32k-unsloth-GRPO-reference-worker-v3.py')
    assert set(spec['files']) == {'adapter_config.json','adapter_model.safetensors','optimizer_rng.pt','checkpoint.json'}


def run(output):
    began = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    record = dict(passed=False, started_UTC=datetime.now(timezone.utc).isoformat(),
                  calls=[], model_dataset_download_bytes=0,
                  convergence_qualified=False, sustained_MFU_qualified=False)
    cid = process = sampler = None
    deadline = began + 7120
    durable = ROOT/'benchmarks/results/training_perf/baseline32k-unsloth-GRPO-reference-v6'

    def call(argv, seconds=10):
        item = subprocess.run(argv, capture_output=True, text=True,
                              timeout=max(.01, min(seconds, deadline-time.monotonic())))
        assert len(item.stdout.encode())+len(item.stderr.encode()) <= 2**20
        record['calls'].append(dict(argv=argv, exit_code=item.returncode,
                                    stdout=item.stdout, stderr=item.stderr))
        assert item.returncode == 0, item.stderr[:4096]
        return item.stdout

    def stop(signum, _):
        raise InterruptedError('Owned reference controller interrupted '+str(signum))

    previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        plan = json.loads(AP.read_text())
        assert plan['root_authorized_once'] and plan['source_review_passed'] and plan['dispatch_allowed']
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == plan['boot_id']
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs'] == [UUID]
        record['queue_ingress'] = queue_ingress(output, plan)
        CPU_CORES = sorted(os.sched_getaffinity(0))
        assert len(CPU_CORES) == 4 and set(CPU_CORES) <= set(range(26)) and set(CPU_CORES) <= set(plan['allowed_CPU_ids'])
        assert CPU_CORES == json.loads((output.parent/'launch.json').read_text())['cores']
        record['actual_CPU_cores'] = CPU_CORES
        resume_gate(plan)
        for name, digest in plan['source_sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
        runtime = json.loads((HERE/'baseline32k-unsloth-large-persistent-runtime-v1.json').read_text())
        installed = json.loads((HERE/'baseline32k-unsloth-large-package-install-v2.json').read_text())
        compat = json.loads((HERE/'baseline32k-unsloth-large-TRL028-import-compat-actual-v1.json').read_text())
        keeper = json.loads(call(['docker', 'inspect', KEEPER]))[0]
        assert runtime['passed'] and installed['passed'] and compat['passed']
        assert keeper['Id'] == runtime['container_id'] == installed['container_id'] == compat['keeper_id']
        assert keeper['State']['Running'] and keeper['Config']['Labels']['gemma-swe.unsloth-owner'] == 'baseline32k-unsloth-large-persistent-runtime-v1'
        config = keeper['HostConfig']
        assert config['Memory'] == config['MemorySwap'] == 16*2**30 and config['CpusetCpus'] == '41'
        assert not config.get('DeviceRequests') and not config.get('Devices')
        assert sorted(keeper['Mounts'], key=lambda m: m['Destination']) == sorted(runtime['mounts'], key=lambda m: m['Destination'])
        started = datetime.fromisoformat(keeper['State']['StartedAt'][:26]+'+00:00')
        assert (started+timedelta(seconds=21600)-datetime.now(timezone.utc)).total_seconds() > 7200
        assert NAME not in call(['docker', 'ps', '-a', '--format', '{{.Names}}']).splitlines()
        assert not durable.exists()
        durable.mkdir(mode=0o770)
        durable.chmod(0o770)
        (durable/'work').mkdir(mode=0o770)
        (durable/'work').chmod(0o770)
        record.update(root_admission_sha256=hashlib.sha256(AP.read_bytes()).hexdigest(),
                      durable_output=str(durable), output_monitor_limit_bytes=2*2**30,
                      output_limit_scope='Monitored aggregate with384MiB per-file RLIMIT; not a filesystem aggregate quota.',
                      keeper_id=keeper['Id'])
        command = ['docker', 'create', '--name', NAME, '--label', 'gemma-swe.unsloth-owner='+OWNER,
                   '--pull', 'never', '--runtime', 'runc', '--gpus', 'device='+UUID,
                   '--network', 'none', '--read-only', '--memory', '48g', '--memory-swap', '48g',
                   '--cpuset-cpus', ','.join(map(str, CPU_CORES)), '--cpus', '4', '--pids-limit', '512',
                   '--ulimit', 'fsize=402653184:402653184', '--group-add', '1000', '--cap-drop', 'ALL',
                   '--security-opt', 'no-new-privileges', '--log-driver', 'none',
                   '--tmpfs', '/tmp:size=134217728,nosuid,nodev',
                   '--mount', 'type=volume,source=gemma-swe-unsloth-env103-12g-v1,target=/env',
                   '--mount', 'type=bind,source='+str(durable)+',target=/output',
                   '--mount', 'type=bind,source='+plan['worker']['path']+',target=/input/reference.py,readonly',
                   '--workdir', '/output/work']
        for mount in plan['read_only_model_mounts']:
            path = Path(mount['host_path'])
            assert path.is_absolute() and path.exists()
            command += ['--mount', 'type=bind,source='+str(path)+',target='+mount['container_path']+',readonly']
        environment = dict(plan['environment'], NVIDIA_VISIBLE_DEVICES=UUID,
                           NVIDIA_DRIVER_CAPABILITIES='compute,utility', CUDA_VISIBLE_DEVICES=UUID,
                           BASELINE32K_UNSLOTH_GRPO_REFERENCE103_RESUME_ROOT_ALLOWED='1', BASELINE32K_EXPECTED_CPU_IDS=','.join(map(str, CPU_CORES)), BASELINE32K_EXPECTED_RESUME_MANIFEST_SHA256=plan['resume_manifest']['sha256'])
        assert not any(k in environment for k in ('HOME', 'CODEX_HOME'))
        for key, value in environment.items():
            command += ['-e', key+'='+str(value)]
        command += [keeper['Image'], '/usr/bin/timeout', '--signal=TERM', '--kill-after=20s',
                    '7000s', '/env/venv/bin/python', '-B', '/input/reference.py', '--inside']
        cid = call(command).strip()
        actual = json.loads(call(['docker', 'inspect', cid]))[0]
        assert actual['Config']['Labels']['gemma-swe.unsloth-owner'] == OWNER
        assert actual['HostConfig']['DeviceRequests'][0]['DeviceIDs'] == [UUID]
        assert actual['HostConfig']['Memory'] == actual['HostConfig']['MemorySwap'] == 48*2**30
        assert actual['HostConfig']['CpusetCpus'] == ','.join(map(str, CPU_CORES))
        assert actual['HostConfig']['GroupAdd'] == ['1000']
        record['output_permission'] = dict(host_uid=os.getuid(), host_gid=os.getgid(),
                                           mode=oct(durable.stat().st_mode & 0o777), group_add=actual['HostConfig']['GroupAdd'])
        record.update(owned_container_id=cid, device_requests=actual['HostConfig']['DeviceRequests'])
        import sys
        sys.path.insert(0, str(HERE.parent))
        from telemetry import Sampler
        sampler = Sampler(output/'telemetry.csv', plan['GPU_UUIDs'])
        with (output/'consumer.log').open('xb') as log:
            process = subprocess.Popen(['docker', 'start', '-a', cid], stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                assert time.monotonic() < deadline-45, 'Reference deadline'
                assert footprint(durable) <= 2*2**30, 'Owned output monitor threshold'
                assert log.tell() <= 64*2**20, 'Consumer log threshold'
                time.sleep(1)
        record.update(exit_code=process.returncode,
                      container_state=json.loads(call(['docker', 'inspect', cid]))[0]['State'])
        raw = (durable/'reference.json').read_bytes()
        assert len(raw) <= 32*2**20
        result = json.loads(raw)
        record.update(reference_receipt_sha256=hashlib.sha256(raw).hexdigest(),
                      actual_global_step=result.get('actual_global_step'),
                      verified_genuine_GRPO_updates=result.get('verified_genuine_GRPO_updates'),
                      observed_output_bytes=footprint(durable),
                      passed=process.returncode == 0 and result['passed'] and result['closed']
                             and result.get('actual_global_step') == 100
                             and result.get('verified_genuine_GRPO_updates', 0) >= 1
                             and result['continuation']['restore_identity_verified']
                             and result['continuation']['RNG_restore_verified']
                             and result['continuation']['boundary_step'] == 33
                             and result['continuation']['new_callback_count'] == 67
                             and [row['step'] for row in result['steps']] == list(range(34, 101))
                             and footprint(durable) <= 2*2**30)
    except BaseException as error:
        record['error'] = type(error).__name__+': '+str(error)[:4096]
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
        if cid is not None:
            try:
                owned = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=10))[0]
                assert owned['Config']['Labels']['gemma-swe.unsloth-owner'] == OWNER and owned['Id'] == cid
                subprocess.run(['docker', 'stop', '-t', '20', cid], capture_output=True, timeout=25, check=True)
                subprocess.run(['docker', 'rm', cid], capture_output=True, timeout=10, check=True)
                record['owned_consumer_removed'] = True
            except BaseException as error:
                record['cleanup_error'] = str(error)[:4096]
                record['passed'] = False
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
                record['client_timeout_cleanup'] = True
                record['passed'] = False
        if sampler is not None:
            sampler.close()
        record.update(seconds=time.monotonic()-began, finished_UTC=datetime.now(timezone.utc).isoformat())
        (output/'controller.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=record['passed'], output=str(output), seconds=record['seconds'])))
    return 0 if record['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None
        raise SystemExit(run(args.output))
    print('{"default_off":true,"Docker_GPU_calls":0}')
