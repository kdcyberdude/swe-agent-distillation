"""Require the current queue process to hold the actual selected GPU leases."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as XML

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parents[2]
UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445']


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(output):
    admission = json.loads((HERE / 'admitted.json').read_text())
    assert admission['root_authorized_once']
    assert time.time() < admission['expires_unix']
    assert admission['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for path, expected in admission['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    job = output.parent
    assert output.name == 'worker' and job.name == HERE.name
    deadline = time.monotonic() + 5
    while not (job / 'launch.json').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    raw = (job / 'job.json').read_bytes()
    queued = json.loads(raw)
    launch = json.loads((job / 'launch.json').read_text())
    assert launch['pid'] == os.getpid() and launch['job_sha256'] == hashlib.sha256(raw).hexdigest()
    assert launch['boot_id'] == admission['boot_id'] and launch['uuids'] == UUIDS
    assert queued['gpus'] == [0, 2] and queued['kind'] == 'diagnostic'
    assert queued['cpu_threads'] == 1 and queued['max_ram_gib'] == 4 and queued['timeout_seconds'] == 150
    assert queued['max_gpu_memory_mib'] == {'0': 3072, '2': 3072}
    assert launch['source_sha256'] == queued['source_sha256']
    assert all(queued['source_sha256'][p] == v for p, v in admission['source_sha256'].items())
    assert queued['source_sha256'][str(HERE / 'admitted.json')] == hashlib.sha256((HERE / 'admitted.json').read_bytes()).hexdigest()
    assert set(launch['cores']) == os.sched_getaffinity(0) and len(launch['cores']) == 1
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(UUIDS)
    lab = ROOT / 'grpo_workstation_lab/orchestration'
    paths = {str(lab / 'lease.lock'): 'READ', **{str(lab / 'gpu-leases' / (u + '.lock')): 'WRITE' for u in UUIDS}}
    descriptors = {path: [] for path in paths}
    for entry in Path('/proc/self/fd').iterdir():
        try:
            target = os.readlink(entry)
        except FileNotFoundError:
            continue
        if target in descriptors:
            descriptors[target].append(int(entry.name))
    assert all(len(values) == 1 for values in descriptors.values())
    helper = load(RESEARCH / 'baseline32k-current-pm20-GPU0-preflight-worker-v1.py')
    leases = {p: helper.held_fd(values[0], p, paths[p]) for p, values in descriptors.items()}
    assert json.loads((lab / 'state.json').read_text())['active_lab_jobs'] == []
    for uuid in UUIDS:
        gpu = XML.fromstring(subprocess.check_output(['nvidia-smi', '--id='+uuid, '-q', '-x'], text=True, timeout=5)).find('gpu')
        assert gpu.findtext('uuid') == uuid
        assert all(p.findtext('type') == 'G' for p in gpu.findall('processes/process_info'))
    runtime = load(RESEARCH / 'baseline32k-unsloth-E2B-copy-profile-controller-v12.py').verify_copy_runtime(admission)
    return dict(pid=os.getpid(), owned_lease_FDs=leases, runtime=runtime, CPU_ids=launch['cores'])
