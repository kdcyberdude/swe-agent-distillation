"""Default-off root admission entry for the bounded GPU0 passive counter check."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197')
STORAGE = HERE/'baseline32k-new-output-NVMe-resource-v1.json'
STORAGE_SHA = 'a630b650c94ac7f2f2be5f9d1824b6ab56ffa60fbb71363510ecf3923a70ce62'
WORKER = HERE/'baseline32k-current-pm20-GPU0-preflight-worker-v1.py'


def run(output, admission_path):
    admission = json.loads(admission_path.read_text())
    assert admission['root_authorized_once'] and admission['source_review_passed']
    label = admission['queue_label']
    expected = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'
    assert output == expected and not output.exists() and not output.is_symlink()
    until = time.monotonic()+5
    while not (output.parent/'launch.json').exists() and time.monotonic() < until:
        time.sleep(.02)
    queued_raw = (output.parent/'job.json').read_bytes()
    queued = json.loads(queued_raw)
    launch = json.loads((output.parent/'launch.json').read_text())
    assert launch['pid'] == os.getpid()
    assert launch['job_sha256'] == hashlib.sha256(queued_raw).hexdigest()
    assert queued['gpus'] == [0] and queued['timeout_seconds'] == 90
    assert queued['source_sha256'][str(admission_path)] == hashlib.sha256(admission_path.read_bytes()).hexdigest()
    assert hashlib.sha256(STORAGE.read_bytes()).hexdigest() == STORAGE_SHA
    storage = json.loads(STORAGE.read_text())
    assert BASE.is_dir() and not BASE.is_symlink() and BASE.resolve() == BASE
    stat = BASE.stat()
    assert (stat.st_uid, stat.st_gid, stat.st_mode & 0o777, stat.st_dev) == (1000, 1000, 0o770, storage['storage_device'])
    space = os.statvfs(BASE)
    assert space.f_bavail*space.f_frsize >= 10*2**30
    durable = BASE/label
    assert not durable.exists() and not durable.is_symlink()
    durable.mkdir(mode=0o770)
    for filename in ('job.json', 'launch.json'):
        (durable/filename).symlink_to(output.parent/filename)
    output.symlink_to(durable/'worker', target_is_directory=True)
    spec = importlib.util.spec_from_file_location('owned_gpu0_passive_worker', WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    os.environ['BASELINE32K_CURRENT_PM20_GPU0_ROOT_ALLOWED'] = '1'
    resource.setrlimit(resource.RLIMIT_FSIZE, (512*2**20, 512*2**20))

    def expired(*_):
        raise TimeoutError('Root-owned60s passive counter worker bound')

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 60)
    try:
        return worker.run(durable/'worker', admission_path)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--admission', type=Path)
    args = parser.parse_args()
    if args.run:
        raise SystemExit(run(args.output, args.admission.resolve()))
    print('{"default_off":true,"GPU_DSO_Docker_calls":0}')
