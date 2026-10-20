"""Original bounded operation controller plus one read-only native-adapter mount."""
import json
import os
from pathlib import Path
import signal
import subprocess

from inference_adk_qat_attention_probe import IMAGE, sha


def run(spec, output, *, projection=False, decode=False, worker_script=None):
    from gpu_queue import UUIDS
    if projection and decode:
        raise ValueError('Choose one operation')
    if spec['gpu'] not in (0, 2):
        raise ValueError('Require physicalGPU0 orGPU2 only')
    expected = UUIDS[spec['gpu']]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != expected:
        raise ValueError('Require the declared single physicalGPU0 orGPU2 lease')
    if any(sha(path) != digest for path, digest in spec['source_sha256'].items()):
        raise ValueError('Operation source/control changed')
    work = Path(spec['work'])
    if not work.is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Keep generated operation results/caches on the artifact disk')
    output.mkdir(parents=True, exist_ok=False); work.mkdir(parents=True, exist_ok=False)
    command = ['docker', 'run', '--rm', '--name', spec['container'], '--network', 'none',
        '--gpus', 'device=' + expected, '--cpus', '4', '--memory', '22g', '--memory-swap', '22g',
        '--cpuset-cpus', ','.join(str(i) for i in sorted(os.sched_getaffinity(0))),
        '--shm-size', '2g', '--pids-limit', '512',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["capture"]},dst=/capture,readonly',
        '--mount', f'type=bind,src={spec["reference"]},dst=/reference,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--workdir', '/work']
    if projection:
        command += ['--mount', f'type=bind,src={spec["model"]},dst=/model,readonly']
    command += ['--mount', f'type=bind,src={spec["adapter"]},dst=/adapter,readonly']
    env = dict(CUDA_VISIBLE_DEVICES=expected, PYTHONPATH='/code', PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MAX_JOBS='1',
        TORCHINDUCTOR_COMPILE_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TRITON_CACHE_DIR='/work/cache/triton', CUDA_CACHE_PATH='/work/cache/cuda',
        XDG_CACHE_HOME='/work/cache', FLASHINFER_WORKSPACE_BASE='/work/cache/flashinfer')
    for key, value in env.items():
        command += ['--env', key + '=' + value]
    script = worker_script or ('inference_adk_qat_projection_probe.py' if projection else
              'inference_adk_qat_decode_probe.py' if decode else Path(__file__).name)
    command += ['--entrypoint', '/usr/bin/python3', IMAGE,
        '/code/' + script, '--worker', '--capture', '/capture',
        '--reference', '/reference', '--output', '/work/results']
    (output / 'launch.json').write_text(json.dumps(dict(command=command, spec=spec), indent=2) + '\n')
    def stop(signum, frame):
        raise KeyboardInterrupt('Operation stopped by queue')
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with (output / 'operation.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=380, check=True)
        result = json.loads((work / 'results/results.json').read_text())
        if not result['passed'] or result['GPU_UUID'] != expected:
            raise ValueError('Missing successful operation/UUID receipt')
        if decode and (result.get('operation') != 'decode' or result.get('batch') != 128):
            raise ValueError('Missing original batch128 decode operation receipt')
        (output / 'completion.json').write_text(json.dumps(result, indent=2) + '\n')
    finally:
        subprocess.run(['docker', 'rm', '-f', spec['container']], capture_output=True, timeout=20)
        signal.signal(signal.SIGTERM, previous)
