"""Isolated, source-pinned notebook consumer inside the canonical GPU queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from protocol import sha, write

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import UUIDS


def run(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    launch = json.loads((output.parent / 'launch.json').read_text())
    if launch['pid'] != os.getpid() or launch['uuids'] != UUIDS:
        raise ValueError('Exclusive GPUs0–5 queue admission required')
    for path, digest in plan['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Pinned source changed: ' + path)
    consumer = output / 'consumer'; consumer.mkdir()
    for name in ('cache', 'tmp'):
        (consumer / name).mkdir()
    command = ['docker', 'create', '--name', plan['label'], '--label', 'gemma-swe.convergence=' + plan['label'],
        '--pull', 'never', '--runtime', 'runc', '--gpus', '"device=' + plan['gpu_uuid'] + '"',
        '--network', 'none', '--read-only', '--memory', '64g', '--memory-swap', '64g',
        '--cpus', '8', '--cpuset-cpus', ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '--pids-limit', '512', '--shm-size', '2g', '--cap-drop', 'ALL',
        '--user', f'{os.getuid()}:{os.getgid()}',
        '--group-add', str(os.getgid()),
        '--security-opt', 'no-new-privileges', '--log-driver', 'none',
        '--tmpfs', '/tmp:size=134217728,nosuid,nodev', '--workdir', '/output',
        '--mount', f'type=bind,source={consumer},target=/output',
        '--mount', f'type=bind,source={plan["runtime"]},target=/env,readonly',
        '--mount', f'type=bind,source={plan["source_dir"]},target=/input,readonly',
        '--mount', f'type=bind,source={plan["plan_path"]},target=/plan.json,readonly',
        '--mount', 'type=bind,source=/alex/gemma_swe_artifacts,target=/alex/gemma_swe_artifacts,readonly',
        '--mount', f'type=bind,source={ROOT},target={ROOT},readonly']
    env = dict(CUDA_VISIBLE_DEVICES=plan['gpu_uuid'], NVIDIA_VISIBLE_DEVICES=plan['gpu_uuid'],
        NVIDIA_DRIVER_CAPABILITIES='compute,utility', PYTHONPATH='/input', OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HOME='/output/cache/hf',
        TMPDIR='/output/tmp', XDG_CACHE_HOME='/output/cache', TRITON_CACHE_DIR='/output/cache/triton',
        TORCHINDUCTOR_CACHE_DIR='/output/cache/inductor', UNSLOTH_COMPILE_LOCATION='/output/cache/unsloth',
        CUDA_CACHE_PATH='/output/cache/cuda',
        TORCHINDUCTOR_COMPILE_THREADS='1', UNSLOTH_COMPILE_THREADS='1', TOKENIZERS_PARALLELISM='false')
    for key, value in env.items():
        command += ['-e', key + '=' + value]
    command += ['--entrypoint', '/usr/bin/timeout', plan['image'], '--signal=TERM', '--kill-after=10s',
        str(plan['worker_seconds']) + 's', '/env/venv/bin/python', '-B', '/input/worker.py',
        '--plan', '/plan.json', '--output', '/output/run']
    container = subprocess.check_output(command, text=True, timeout=30).strip()
    result = dict(passed=False, closed=False, actual_training_gpu=plan['gpu_uuid'],
        reserved_gpu_uuids=UUIDS, cohort='official single-GPU notebook; all six reserved for isolation')
    started = time.monotonic()
    from telemetry import Sampler
    sampler = Sampler(output / 'telemetry.csv', [plan['gpu_uuid']])
    try:
        with (output / 'consumer.log').open('x') as log:
            process = subprocess.Popen(['docker', 'start', '-a', container], stdout=log, stderr=subprocess.STDOUT)
            code = process.wait(timeout=plan['worker_seconds'] + 30)
        result['exit_code'] = code
        record = consumer / 'run/result.json'
        if record.exists():
            worker = json.loads(record.read_text())
            result['passed'] = code == 0 and worker['passed'] and worker['closed']
            result['worker'] = worker
        else:
            result['error'] = 'Worker exited before publishing a result; retained consumer.log has the first failure'
    finally:
        state = json.loads(subprocess.check_output(['docker', 'inspect', container], text=True, timeout=10))[0]
        if state['Config']['Labels'].get('gemma-swe.convergence') != plan['label']:
            raise RuntimeError('Owned container identity changed')
        if state['State']['Running']:
            subprocess.run(['docker', 'stop', '-t', '10', container], check=True, timeout=25, stdout=subprocess.DEVNULL)
        process.wait(timeout=20)
        sampler.close()
        subprocess.run(['docker', 'rm', container], check=True, timeout=15, stdout=subprocess.DEVNULL)
        result.update(closed=True, wall_seconds=time.monotonic()-started)
        write(output / 'controller.json', result)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output.resolve()))
