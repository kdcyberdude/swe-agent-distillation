"""Default-off, root-admitted read-only Docker consumer for the operation screen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import shutil

HERE = Path(__file__).resolve().parent
IMAGE = 'sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c'
RUNTIME = '/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1'
UUIDS = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4,GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
OWNER = 'baseline32k-native-tail-trim-attention-v2'


def docker_command(output):
    return ['docker', 'create', '--name', 'gemma-swe-' + OWNER,
        '--label', 'gemma-swe.unsloth-owner=' + OWNER, '--pull', 'never',
        '--runtime', 'runc', '--gpus', '"device=' + UUIDS + '"', '--network', 'none',
        '--read-only', '--memory', '4g', '--memory-swap', '4g', '--cpuset-cpus', str(next(iter(os.sched_getaffinity(0)))),
        '--cpus', '1', '--pids-limit', '128', '--cap-drop', 'ALL', '--cap-add', 'DAC_READ_SEARCH',
        '--group-add', str(os.getgid()), '--security-opt', 'no-new-privileges', '--log-driver', 'none',
        '--tmpfs', '/tmp:size=67108864,nosuid,nodev',
        '--mount', 'type=bind,source=' + RUNTIME + ',target=/env,readonly',
        '--mount', 'type=bind,source=' + str(HERE) + ',target=/input,readonly',
        '--mount', 'type=bind,source=' + str(output) + ',target=/output',
        '-e', 'ADMITTED_CPU=' + str(next(iter(os.sched_getaffinity(0)))), '-e', 'CUDA_VISIBLE_DEVICES=' + UUIDS, '-e', 'NVIDIA_VISIBLE_DEVICES=' + UUIDS,
        '-e', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
        '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1',
        '-e', 'UNSLOTH_GEMMA4_FLASH_SLIDING=1', '-e', 'UNSLOTH_BANDED_SDPA=0',
        '--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=3s', '120s',
        '/env/venv/bin/python', '-B', '/input/worker.py', '--run', '--output', '/output/probe']


def run(output):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUIDS
    assert len(os.sched_getaffinity(0)) == 1 and os.sched_getaffinity(0) <= set(range(26))
    closure = json.loads((HERE / 'closure.json').read_text())
    for path, expected in closure.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    from gate import check
    admission = check(output)
    durable = Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197') / OWNER
    assert not output.exists() and not durable.exists()
    assert shutil.disk_usage(durable.parent).free >= 8 * 2**30
    durable.mkdir(mode=0o770)
    durable.chmod(0o770)
    output.symlink_to(durable, target_is_directory=True)
    began = time.monotonic()
    cid = None
    record = dict(passed=False, owner=OWNER, image=IMAGE, ingress=admission, command=docker_command(output.resolve()),
                  source_closure_sha256=hashlib.sha256((HERE / 'closure.json').read_bytes()).hexdigest())
    try:
        cid = subprocess.check_output(record['command'], text=True, timeout=10).strip()
        state = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=5))[0]
        assert state['Config']['Labels']['gemma-swe.unsloth-owner'] == OWNER
        assert state['HostConfig']['Memory'] == state['HostConfig']['MemorySwap'] == 4 * 2**30
        assert state['HostConfig']['CpusetCpus'] == str(next(iter(os.sched_getaffinity(0))))
        assert state['HostConfig']['ReadonlyRootfs'] and state['HostConfig']['NetworkMode'] == 'none'
        assert state['HostConfig']['DeviceRequests'][0]['DeviceIDs'] == UUIDS.split(',')
        check(output)
        record['owned_container_id'] = cid
        with (output / 'consumer.log').open('xb') as log:
            completed = subprocess.run(['docker', 'start', '-a', cid], stdout=log,
                                       stderr=subprocess.STDOUT, timeout=128)
        result = json.loads((output / 'probe/result.json').read_text())
        record.update(exit_code=completed.returncode, passed=completed.returncode == 0 and result['passed'] and result['closed'])
    except BaseException as error:
        record['error'] = type(error).__name__ + ': ' + str(error)[:4096]
    finally:
        if cid is not None:
            try:
                actual = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=5))[0]
                assert actual['Config']['Labels']['gemma-swe.unsloth-owner'] == OWNER
                subprocess.run(['docker', 'stop', '-t', '3', cid], capture_output=True, timeout=6, check=True)
                subprocess.run(['docker', 'rm', cid], capture_output=True, timeout=5, check=True)
                record['owned_container_removed'] = True
            except BaseException as error:
                record.update(passed=False, cleanup_error=str(error)[:4096])
        record['seconds'] = time.monotonic() - began
        record['output_bytes'] = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
        record['passed'] &= record['output_bytes'] < 384 * 2**20
        (output / 'controller.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(passed=record['passed'], output=str(output))))
    return 0 if record['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None
        raise SystemExit(run(args.output))
    print('{"default_off":true,"GPU_Docker_calls":0}')
