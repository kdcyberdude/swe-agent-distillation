"""Run the separately admitted large QAT32K sharding screen; retain durable outputs."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import fcntl
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
AP = HERE/'baseline32k-unsloth-large-copy-profile-admitted-v14.json'
SNAPSHOT = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1')
COPY_BRIDGE = HERE/'baseline32k-unsloth103-readonly-copy-runtime-actual-v1.json'
COPY_BRIDGE_SHA = '933a637899783b714493b57a57da44354ba8d5f36f9497066a0f459e21422886'
COPY_PROOF_SHA = 'f74b1e87545e6f5afdfab7b810ac49e3c07638bfec982a0574b073eef24ef1ce'
ORIGIN_GATE_SHA = '104fa7d817aad9d704350e45b05980e2c521fa7b72e074c15ad8340c308d7a59'
IMAGE = 'sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c'
NAME = 'gemma-swe-unsloth-large-copy-profile-v14'
OWNER = 'baseline32k-unsloth-large-copy-profile-v14'
DURABLE_BASE = Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197')
STORAGE_RESOURCE = HERE/'baseline32k-new-output-NVMe-resource-v1.json'
STORAGE_RESOURCE_SHA = 'a630b650c94ac7f2f2be5f9d1824b6ab56ffa60fbb71363510ecf3923a70ce62'


def footprint(path):
    total=0
    for item in path.rglob('*'):
        try:value=item.lstat()
        except FileNotFoundError:continue
        if stat.S_ISREG(value.st_mode):total+=value.st_size
    return total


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
    assert queued['gpus'] == [0, 1, 5] and queued['timeout_seconds'] == 1000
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


def prepare_durable(plan):
    """Create only this new bounded job output under the admitted NVMe base."""
    assert plan['durable_storage_base'] == str(DURABLE_BASE)
    raw = STORAGE_RESOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == STORAGE_RESOURCE_SHA
    assert plan['source_sha256'][str(STORAGE_RESOURCE)] == STORAGE_RESOURCE_SHA
    resource = json.loads(raw)
    assert resource['base'] == str(DURABLE_BASE) and resource['only_NEW_job_outputs'] is True
    assert resource['retained_inputs_and_old_outputs_moved'] is False
    assert os.getuid() == os.getgid() == 1000
    assert DURABLE_BASE.is_dir() and not DURABLE_BASE.is_symlink() and DURABLE_BASE.resolve() == DURABLE_BASE
    base_stat = DURABLE_BASE.stat()
    assert (base_stat.st_uid, base_stat.st_gid, base_stat.st_mode & 0o777) == (1000, 1000, 0o770)
    assert base_stat.st_dev == resource['storage_device']
    space = os.statvfs(DURABLE_BASE)
    free = space.f_bavail * space.f_frsize
    assert free >= 8*2**30 + 2*2**30 + 4*2**30, 'Fresh output floor plus separate bounded output and private cache budgets'
    durable = DURABLE_BASE/OWNER
    project_link = ROOT/'benchmarks/results/training_perf'/OWNER
    assert not durable.exists() and not durable.is_symlink()
    assert not project_link.exists() and not project_link.is_symlink()
    durable.mkdir(mode=0o770)
    durable.chmod(0o770)
    (durable/'work').mkdir(mode=0o770)
    (durable/'work').chmod(0o770)
    for path in (durable, durable/'work'):
        stat = path.stat()
        assert (stat.st_uid, stat.st_gid, stat.st_mode & 0o777, stat.st_dev) == (1000, 1000, 0o770, base_stat.st_dev)
    cache = DURABLE_BASE/(OWNER+'-cache')
    assert plan['private_cache_path']==str(cache)
    assert not cache.exists() and not cache.is_symlink()
    cache.mkdir(mode=0o770);cache.chmod(0o770)
    for suffix in ('tmp','unsloth','hf','triton','inductor','torch','pycache'):
        (cache/suffix).mkdir(mode=0o770)
    cache_stat=cache.stat()
    assert (cache_stat.st_uid,cache_stat.st_gid,cache_stat.st_mode & 0o777,cache_stat.st_dev)==(1000,1000,0o770,base_stat.st_dev)
    project_link.symlink_to(durable, target_is_directory=True)
    assert project_link.resolve() == durable and project_link.is_symlink()
    return durable, project_link, dict(resource_sha256=STORAGE_RESOURCE_SHA,
        storage_base=str(DURABLE_BASE), actual_output_path=str(durable), project_result_link=str(project_link),
        private_cache_path=str(cache), output_monitor_bytes=2*2**30, cache_monitor_bytes=4*2**30,
        storage_device=base_stat.st_dev, storage_free_bytes_at_creation=free,
        required_free_bytes=8*2**30 + 2*2**30 + 4*2**30, UID=1000, GID=1000, mode='0o770',
        only_new_outputs=True, retained_inputs_and_old_outputs_moved=False)


PRIVATE_CACHE_ENV = dict(TMPDIR='/cache/tmp', XDG_CACHE_HOME='/cache',
    UNSLOTH_COMPILE_LOCATION='/cache/unsloth', HF_HOME='/cache/hf',
    TRITON_CACHE_DIR='/cache/triton', TORCHINDUCTOR_CACHE_DIR='/cache/inductor',
    TORCH_HOME='/cache/torch', PYTHONPYCACHEPREFIX='/cache/pycache')


def stat_signature(path):
    item=Path(path).lstat()
    return [item.st_dev,item.st_ino,item.st_size,item.st_mtime_ns,item.st_ctime_ns,item.st_mode,item.st_uid,item.st_gid]


def verify_copy_runtime(plan):
    """Recheck listed-file stats and21sourcecontents; never implyfull payload rehash."""
    assert plan['readonly_copy_runtime_bridge']==dict(path=str(COPY_BRIDGE),sha256=COPY_BRIDGE_SHA)
    assert plan['source_sha256'][str(COPY_BRIDGE)]==COPY_BRIDGE_SHA
    raw=COPY_BRIDGE.read_bytes();assert len(raw)<=64*2**20 and hashlib.sha256(raw).hexdigest()==COPY_BRIDGE_SHA
    bridge=json.loads(raw)
    assert bridge['passed_CPU_metadata_source_bridge'] and bridge['selection_count']==103
    assert bridge['boot_id']==plan['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert bridge['snapshot_path']==str(SNAPSHOT) and bridge['stat_stable_during_bridge']
    assert bridge['copy_proof']['sha256']==COPY_PROOF_SHA and bridge['origin_gate']['sha256']==ORIGIN_GATE_SHA
    assert bridge['pre_stat_map']==bridge['post_stat_map']
    for relative,expected in bridge['post_stat_map'].items():
        path=Path(relative);assert not path.is_absolute() and '..' not in path.parts
        assert stat_signature(SNAPSHOT/path)==expected, 'Touched copied-runtime snapshot: '+relative
    assert len(bridge['current_source_refs'])==21 and len(bridge['installed_package_versions'])==103
    for relative,item in bridge['current_source_refs'].items():
        path=Path(item['path']);assert path==SNAPSHOT/'venv/lib/python3.12/site-packages'/relative
        assert path.stat().st_size==item['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    assert bridge['installed_source_sha256']['trl/import_utils.py']=='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3'
    return dict(bridge_sha256=COPY_BRIDGE_SHA,copy_proof_sha256=COPY_PROOF_SHA,origin_gate_sha256=ORIGIN_GATE_SHA,
        origin_keeper_id=bridge['origin_keeper_id'],snapshot_path=str(SNAPSHOT),listed_stat_count=len(bridge['post_stat_map']),
        current21sources_hashmatched=True,full_payload_immutability=None,new_install=False,
        scope='Origin installation/sourcegate retained as historical provenance; no live keeper or originalID reuse.')


def consumer_command(plan, durable, CPU_CORES):
    assert len(CPU_CORES)==4 and set(CPU_CORES)<=set(plan['allowed_CPU_ids'])
    cache=DURABLE_BASE/(OWNER+'-cache')
    assert plan['private_cache_path']==str(cache)
    assert cache.parent==durable.parent and cache!=durable and durable not in cache.parents
    command = ['docker', 'create', '--name', NAME, '--label', 'gemma-swe.unsloth-owner='+OWNER,
           '--pull', 'never', '--runtime', 'runc', '--gpus', '"device='+','.join(plan['GPU_UUIDs'])+'"',
           '--network', 'none', '--read-only', '--memory', '48g', '--memory-swap', '48g',
           '--cpuset-cpus', ','.join(map(str, CPU_CORES)), '--cpus', '4', '--pids-limit', '512',
           '--ulimit', 'fsize=1180696576:1180696576', '--group-add', str(os.getgid()), '--cap-drop', 'ALL', '--cap-add', 'DAC_READ_SEARCH',
           '--security-opt', 'no-new-privileges', '--log-driver', 'none',
           '--tmpfs', '/tmp:size=134217728,nosuid,nodev',
           '--mount', 'type=bind,source='+str(SNAPSHOT)+',target=/env,readonly',
           '--mount', 'type=bind,source='+str(durable)+',target=/output',
           '--mount', 'type=bind,source='+str(cache)+',target=/cache',
           '--mount', 'type=bind,source='+plan['worker']['path']+',target=/input/reference.py,readonly',
           '--workdir', '/output/work']
    for mount in plan['read_only_model_mounts']:
        path = Path(mount['host_path'])
        assert path.is_absolute() and path.exists()
        command += ['--mount', 'type=bind,source='+str(path)+',target='+mount['container_path']+',readonly']
    visible = ','.join(plan['GPU_UUIDs'])
    environment = dict(plan['environment'], NVIDIA_VISIBLE_DEVICES=visible,
               NVIDIA_DRIVER_CAPABILITIES='compute,utility', CUDA_VISIBLE_DEVICES=visible,
               BASELINE32K_UNSLOTH_LARGE_SHARDED_V11_ROOT_ALLOWED='1', BASELINE32K_EXPECTED_CPU_IDS=','.join(map(str, CPU_CORES)))
    assert not any(k in environment for k in ('HOME', 'CODEX_HOME'))
    for key,value in PRIVATE_CACHE_ENV.items():
        assert environment.get(key)==value, 'Private copied-runtime cache field: '+key
    for key, value in environment.items():
        command += ['-e', key+'='+str(value)]
    command += [IMAGE, '/usr/bin/timeout', '--signal=TERM', '--kill-after=20s',
            '900s', '/env/venv/bin/python', '-B', '/input/reference.py', '--inside']
    return command


def run(output):
    began = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    record = dict(passed=False, started_UTC=datetime.now(timezone.utc).isoformat(),
                  calls=[], model_dataset_download_bytes=0,
                  convergence_qualified=False, sustained_MFU_qualified=False)
    cid = process = sampler = None
    deadline = began + 980
    durable = None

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
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs'] and len(plan['GPU_UUIDs']) == 3
        record['queue_ingress'] = queue_ingress(output, plan)
        CPU_CORES = sorted(os.sched_getaffinity(0))
        assert len(CPU_CORES) == 4 and set(CPU_CORES) <= set(plan['allowed_CPU_ids'])
        assert CPU_CORES == json.loads((output.parent/'launch.json').read_text())['cores']
        record['actual_CPU_cores'] = CPU_CORES
        for name, digest in plan['source_sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
        record['copied_runtime_before_create'] = verify_copy_runtime(plan)
        assert call(['docker','image','inspect','--format','{{.Id}}',IMAGE]).strip() == IMAGE
        assert NAME not in call(['docker', 'ps', '-a', '--format', '{{.Names}}']).splitlines()
        durable, project_link, storage = prepare_durable(plan)
        record['durable_storage'] = storage
        record.update(root_admission_sha256=hashlib.sha256(AP.read_bytes()).hexdigest(),
                      durable_output=str(durable), output_monitor_limit_bytes=2*2**30, cache_monitor_limit_bytes=4*2**30,
                      output_limit_scope='Separate2GiB output and4GiB private-cache monitors; total6GiB,1126MiB per-file RLIMIT; not a filesystem aggregate quota.',
                      copied_runtime_bridge_sha256=COPY_BRIDGE_SHA,
                      origin_keeper_id_historical=record['copied_runtime_before_create']['origin_keeper_id'])
        command = consumer_command(plan, durable, CPU_CORES)
        cid = call(command).strip()
        actual = json.loads(call(['docker', 'inspect', cid]))[0]
        assert actual['Config']['Labels']['gemma-swe.unsloth-owner'] == OWNER
        assert actual['HostConfig']['DeviceRequests'][0]['DeviceIDs'] == plan['GPU_UUIDs']
        assert actual['HostConfig']['Memory'] == actual['HostConfig']['MemorySwap'] == 48*2**30
        assert actual['HostConfig']['CpusetCpus'] == ','.join(map(str, CPU_CORES))
        assert actual['HostConfig']['GroupAdd'] == [str(os.getgid())]
        assert actual['HostConfig']['CapDrop'] == ['ALL'] and actual['HostConfig']['CapAdd'] == ['CAP_DAC_READ_SEARCH']
        env_mount = next(m for m in actual['Mounts'] if m['Destination']=='/env')
        assert env_mount['Type']=='bind' and env_mount['Source']==str(SNAPSHOT) and not env_mount['RW']
        cache_mount=next(m for m in actual['Mounts'] if m['Destination']=='/cache')
        assert cache_mount['Type']=='bind' and cache_mount['Source']==plan['private_cache_path'] and cache_mount['RW']
        assert actual['Config']['WorkingDir']=='/output/work'
        actual_env=dict(x.split('=',1) for x in actual['Config']['Env'] if '=' in x)
        assert all(actual_env.get(k)==v for k,v in PRIVATE_CACHE_ENV.items())
        record['copied_runtime_before_start'] = verify_copy_runtime(plan)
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
                assert footprint(Path(plan['private_cache_path'])) <= 4*2**30, 'Owned private cache monitor threshold'
                assert log.tell() <= 64*2**20, 'Consumer log threshold'
                time.sleep(1)
        record.update(exit_code=process.returncode,
                      container_state=json.loads(call(['docker', 'inspect', cid]))[0]['State'])
        raw = (durable/'reference.json').read_bytes()
        assert len(raw) <= 32*2**20
        result = json.loads(raw)
        profile=result.get('generation_profile')
        record['generation_profile_scope'] = dict(observer=profile, trace_acceptance_limit_bytes=16*2**20,
            hardware_MFU_qualified=False, bandwidth_qualified=False,
            scope='Observer acceptance/errors are separate from actual2callback/genuine-update functional result. No profile speed promotion.')
        record.update(reference_receipt_sha256=hashlib.sha256(raw).hexdigest(),
                      actual_global_step=result.get('actual_global_step'),
                      verified_genuine_GRPO_updates=result.get('verified_genuine_GRPO_updates'),
                      observed_output_bytes=footprint(durable),
                      observed_private_cache_bytes=footprint(Path(plan['private_cache_path'])),
                      passed=process.returncode == 0 and result['passed'] and result['closed']
                             and result.get('actual_global_step') == 2
                             and result.get('verified_genuine_GRPO_updates', 0) >= 1
                             and footprint(durable) <= 2*2**30
                             and footprint(Path(plan['private_cache_path'])) <= 4*2**30)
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
