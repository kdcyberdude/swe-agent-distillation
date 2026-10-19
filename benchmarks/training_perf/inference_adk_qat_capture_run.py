"""Queue-owned single-GPU capture in the original immutable native image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from gpu_queue import UUIDS

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def command(spec, work, name):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUIDS[0]:
        raise ValueError('Require the queue lease for physicalGPU0 only')
    if any(sha(path) != digest for path, digest in spec['source_sha256'].items()):
        raise ValueError('Capture source or original inputs changed')
    if spec['requests_sha256'] != sha(spec['requests']):
        raise ValueError('Original natural prompt IDs changed')
    result = ['docker', 'run', '--name', name, '--rm', '--network', 'none',
        '--gpus', 'device=' + UUIDS[0], '--cpus', '4',
        '--cpuset-cpus', ','.join(str(i) for i in sorted(os.sched_getaffinity(0))),
        '--memory', '24g', '--memory-swap', '24g', '--shm-size', '2g', '--pids-limit', '512',
        '--mount', f'type=bind,src={spec["model"]},dst=/model,readonly',
        '--mount', f'type=bind,src={spec["requests"]},dst=/requests.jsonl,readonly',
        '--mount', f'type=bind,src={spec["capture_source"]},dst=/code/capture.py,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--workdir', '/work']
    env = dict(CUDA_VISIBLE_DEVICES=UUIDS[0], HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        MAX_JOBS='1', TORCHINDUCTOR_COMPILE_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
        VLLM_WORKER_MULTIPROC_METHOD='spawn', PYTHONPATH='/code', TMPDIR='/work/tmp',
        XDG_CACHE_HOME='/work/cache', VLLM_CACHE_ROOT='/work/cache/vllm',
        TORCHINDUCTOR_CACHE_DIR='/work/cache/inductor', TRITON_CACHE_DIR='/work/cache/triton',
        CUDA_CACHE_PATH='/work/cache/cuda', FLASHINFER_WORKSPACE_BASE='/work/cache/flashinfer')
    for key, value in env.items():
        result += ['--env', key + '=' + value]
    return result + ['--entrypoint', '/usr/bin/python3', IMAGE, '/code/capture.py',
        '/model', '/requests.jsonl', spec['requests_sha256'], '/work/capture',
        *(['--full-attention'] if spec.get('full_attention') else [])]


def run(spec, output):
    work = Path(spec['work'])
    if not work.is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Keep capture, caches and generated data on the artifact disk')
    argv = command(spec, work, spec['container'])
    output.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=False)
    (work / 'tmp').mkdir()
    (output / 'launch.json').write_text(json.dumps(dict(command=argv, spec=spec), indent=2) + '\n')
    began = time.monotonic()
    def stop(signum, frame):
        raise KeyboardInterrupt('Capture stopped by the queue')
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with (output / 'capture.log').open('x') as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=380, check=True)
        manifest = json.loads((work / 'capture/manifest.json').read_text())
        if manifest['GPU_UUID'] != UUIDS[0] or manifest['requests_sha256'] != spec['requests_sha256']:
            raise ValueError('Capture receipt differs from its source/lease')
        (output / 'completion.json').write_text(json.dumps(dict(completed=True,
            seconds=time.monotonic() - began, manifest=manifest,
            scope='Single natural input capture only; no accuracy, MFU or backend promotion.'), indent=2) + '\n')
    finally:
        subprocess.run(['docker', 'rm', '-f', spec['container']], capture_output=True, timeout=20)
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()), args.output)
