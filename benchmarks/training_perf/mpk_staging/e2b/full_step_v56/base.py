"""Nine-response native-only diagnostic; dispatch only through the GPU queue."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess

UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
ROOT = Path('/home/kd/Desktop/proj/gemma_swe')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value, indent=2) + '\n')


def read_spec(path, expected):
    if sha(path) != expected:
        raise ValueError('Frozen spec changed')
    spec = json.loads(Path(path).read_text())
    if spec['schema'] != 'e2b-full-step/v56' or spec['uuid'] != UUID or spec['image'] != IMAGE:
        raise ValueError('Original native E2B GPU1 required')
    if spec['responses'] != 9 or spec['timeout_seconds'] != 450:
        raise ValueError('Bounded nine-response diagnostic required')
    for name, value in spec['source_sha256'].items():
        if sha(name) != value:
            raise ValueError('Frozen source/input changed: ' + name)
    if not Path(spec['bundle']).is_relative_to(ART) or not Path(spec['output']).is_relative_to(ART):
        raise ValueError('Private artifacts required')
    from gates import validate_public_input
    validate_public_input(json.loads(Path(spec['input']).read_text()))
    reference = json.loads(Path(spec['reference']).read_text())
    if len(reference['token_ids']) != 335 or reference['finish_reason'] != 'stop':
        raise ValueError('Original unmodified native335 reference required')
    return spec


def command(spec, path, expected):
    output = Path(spec['output'])
    bundle = spec['bundle']
    cmd = ['docker', 'run', '--rm', '--name', spec['container'], '--network', 'none',
        '--gpus', 'device=' + UUID, '--cpus', '8', '--memory', '32g', '--shm-size', '8g']
    cmd += ['--cpuset-cpus',','.join(str(i) for i in sorted(os.sched_getaffinity(0))[:8])]
    env = dict(CUDA_VISIBLE_DEVICES=UUID, E2B_BOUNDARY_ADMITTED=spec['label'],
        PYTHONPATH=bundle, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', MAX_JOBS='1', TORCHINDUCTOR_COMPILE_THREADS='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_ENABLE_V1_MULTIPROCESSING='0',
        ADK_NATIVE_IDENTITY_DIR='/out/generation/identity',
        E2B_BOUNDARY_INVENTORY=bundle + '/inventory.json')
    env['ADK_MPK_ADMITTED']=spec['label']
    env['PYTHONPATH']=':'.join((bundle,spec['runtime_source']+'/python',spec['dependencies']))
    for name, value in env.items(): cmd += ['-e', name + '=' + value]
    mounts = [(bundle, bundle, True), (str(output), '/out', False), (str(output),str(output),False)]
    mounts += [(p, p, True) for p in spec['mounts']]
    for source, target, readonly in mounts:
        cmd += ['--mount', f'type=bind,source={source},target={target}' + (',readonly' if readonly else '')]
    return cmd + ['--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=15s',
        '450s', '/usr/bin/python3', bundle + '/run.py', 'worker', '--spec', str(path), '--spec-sha256', expected]


def outer(spec, path, expected):
    jobdir = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / spec['label']
    job = json.loads((jobdir / 'job.json').read_text())
    if job['gpus'] != [1] or job['label'] != spec['label'] or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID or Path(os.environ.get('TMPDIR', '')).resolve() != (jobdir / 'tmp').resolve():
        raise PermissionError('Only the primary bounded GPU queue may dispatch')
    output = Path(spec['output']); output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path(spec['cache_manifest']).read_text())
    if len(manifest['files']) != 1174 or manifest['image_id'] != IMAGE:
        raise ValueError('Original closed native compiler cache required')
    for row in manifest['files']:
        relative = Path(row['relative'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'cache':
            raise ValueError('Invalid native cache relative path')
        source = Path(spec['cache_seed']) / relative
        if source.is_symlink() or sha(source) != row['sha256'] or source.stat().st_size != row['bytes']:
            raise ValueError('Closed native cache changed')
        target = output / 'generation' / relative
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    cmd = command(spec, path, expected)
    write(output / 'launch.json', dict(command=cmd, spec_sha256=expected))
    def stop(signum, frame): raise SystemExit(128 + signum)
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        subprocess.run(cmd, timeout=480, check=True)
    finally:
        subprocess.run(['docker', 'rm', '-f', spec['container']], timeout=20, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM, previous)
