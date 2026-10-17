"""Bounded pinned-image launcher; source/input validation stays CPU-only."""
from pathlib import Path
import os
import subprocess
from screen import validate, UUID, write

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def run(path, expected):
    spec = validate(path, expected)
    output = Path(spec['output']).parent; output.mkdir(exist_ok=False)
    (output / 'tmp').mkdir(); (output / 'cache').mkdir()
    bundle = path.parent
    cmd = ['docker', 'run', '--rm', '--name', spec['label'], '--network', 'none',
        '--gpus', 'device=' + UUID, '--cpus', '4', '--cpuset-cpus',
        ','.join(str(i) for i in sorted(os.sched_getaffinity(0))[:4]), '--memory', '8g', '--shm-size', '1g']
    env = dict(CUDA_VISIBLE_DEVICES=UUID, ADK_MPK_ADMITTED=spec['label'],
        PYTHONPATH=str(bundle), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', MAX_JOBS='1', MIRAGE_HOME=spec['source'],
        TMPDIR=str(output / 'tmp'), CUDA_CACHE_PATH=str(output / 'cache'))
    for name, value in env.items(): cmd += ['-e', name + '=' + value]
    mounts = [(bundle, True), (output, False), (Path(spec['native_audit']).parent, True),
        (Path(spec['native_capture_payload']), True), (Path(spec['native_floor']).parent, True),
        (Path(spec['source']).parent, True), (Path(spec['dependencies']).parent, True)]
    mounts += [((Path(spec['source']) / 'deps' / name).resolve(), True) for name in ('cutlass', 'json', 'z3')]
    for source, readonly in mounts:
        cmd += ['--mount', f'type=bind,source={source},target={source}' + (',readonly' if readonly else '')]
    cmd += ['--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=10s', '180s',
        '/usr/bin/python3', '-B', str(bundle / 'screen.py'), '--spec', str(path), '--spec-sha256', expected]
    write(output / 'launch.json', dict(command=cmd, spec_sha256=expected))
    try:
        result = subprocess.run(cmd, timeout=200)
        write(output / 'outer_receipt.json', dict(returncode=result.returncode))
        result.check_returncode()
    finally:
        subprocess.run(['docker', 'rm', '-f', spec['label']], timeout=15, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
