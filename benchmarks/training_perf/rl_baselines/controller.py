"""Exclusive queue ingress, bounded immutable runtime, all-six bytes and board energy."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from common import sha, write

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gpu_queue import UUIDS


def run(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    result = dict(name=plan['name'], passed=False, closed=False, all_six_actual_training_required=True)
    container = process = sampler = counters = None
    begun = time.monotonic()
    try:
        until = time.monotonic() + 5
        while not (output.parent / 'launch.json').exists() and time.monotonic() < until:
            time.sleep(.02)
        launch = json.loads((output.parent / 'launch.json').read_text())
        if launch['pid'] != os.getpid() or launch['gpus'] != list(range(6)) or launch['uuids'] != UUIDS:
            raise ValueError('Exclusive canonical queue admission required')
        for path, digest in plan['sources'].items():
            if sha(path) != digest:
                raise ValueError('Pinned source changed: ' + path)
        cores = sorted(os.sched_getaffinity(0))
        durable = output / 'consumer'; durable.mkdir()
        for name in ('cache', 'tmp'):
            (durable / name).mkdir()
        command = ['docker', 'create', '--name', plan['label'], '--label', 'gemma-swe.rl-baseline=' + plan['label'],
            '--pull', 'never', '--runtime', 'runc', '--gpus', '"device=' + ','.join(UUIDS) + '"',
            '--network', 'none', '--read-only', '--memory', '180g', '--memory-swap', '180g',
            '--cpus', '24', '--cpuset-cpus', ','.join(map(str, cores)), '--pids-limit', '2048',
            '--shm-size', '2g', '--cap-drop', 'ALL', '--group-add', str(os.getgid()),
            '--security-opt', 'no-new-privileges', '--log-driver', 'none',
            '--tmpfs', '/tmp:size=134217728,nosuid,nodev', '--workdir', '/output',
            '--mount', 'type=bind,source=' + str(durable) + ',target=/output',
            '--mount', 'type=bind,source=' + plan['runtime'] + ',target=/env,readonly',
            '--mount', 'type=bind,source=' + plan['source_dir'] + ',target=/input,readonly',
            '--mount', 'type=bind,source=' + plan['plan_path'] + ',target=/plan.json,readonly',
            '--mount', 'type=bind,source=' + plan['artifact_root'] + ',target=' + plan['artifact_root'] + ',readonly',
            '--mount', 'type=bind,source=' + str(ROOT) + ',target=' + str(ROOT) + ',readonly']
        environment = dict(NVIDIA_VISIBLE_DEVICES=','.join(UUIDS), CUDA_VISIBLE_DEVICES=','.join(UUIDS),
            NVIDIA_DRIVER_CAPABILITIES='compute,utility', PYTHONPATH='/input', OMP_NUM_THREADS='4',
            MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
            HF_HOME='/output/cache/hf', TMPDIR='/output/tmp', XDG_CACHE_HOME='/output/cache',
            TORCHINDUCTOR_COMPILE_THREADS='1', UNSLOTH_COMPILE_THREADS='1',
            NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1', TOKENIZERS_PARALLELISM='false',
            RL_BASELINE_REPO_ROOT=str(ROOT))
        for name, value in environment.items():
            command += ['-e', name + '=' + value]
        command += ['--entrypoint', '/usr/bin/timeout', plan['image'], '--signal=TERM', '--kill-after=10s',
                    str(plan['worker_seconds']) + 's', '/env/venv/bin/python', '-B', '-m', 'torch.distributed.run',
                    '--nnodes=1', '--nproc-per-node=6', '--rdzv-backend=static', '--master-addr=127.0.0.1',
                    '--master-port=29723', '--max-restarts=0', '--monitor-interval=1', '--',
                    '/input/' + plan['worker'], '--plan', '/plan.json', '--output', '/output/run']
        container = subprocess.check_output(command, text=True, timeout=30).strip()
        from telemetry import Sampler
        sampler = Sampler(output / 'telemetry.csv', UUIDS)
        spec = importlib.util.spec_from_file_location('byte_sampler', plan['byte_sampler'])
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        counters = module.start_counter_host(durable, output, container, result, dict(queue_label=plan['label']))
        with (output / 'consumer.log').open('x') as log:
            process = subprocess.Popen(['docker', 'start', '-a', container], stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if time.monotonic() - begun > plan['worker_seconds'] + 45:
                    raise TimeoutError('Bounded owned controller')
                counters.poll()
                time.sleep(.5)
        result['exit_code'] = process.returncode
        results = [json.loads((durable / 'run' / ('rank' + str(i)) / 'result.json').read_text()) for i in range(6)]
        result['passed'] = process.returncode == 0 and all(r['passed'] and r['closed'] for r in results)
        result['ranks'] = [dict(rank=r['rank'], passed=r['passed'], error=r.get('error')) for r in results]
    except BaseException as error:
        result.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        if container:
            state = json.loads(subprocess.check_output(['docker', 'inspect', container], text=True, timeout=10))[0]
            if state['Config']['Labels'].get('gemma-swe.rl-baseline') != plan['label']:
                raise RuntimeError('Owned container identity changed')
            if state['State']['Running']:
                subprocess.run(['docker', 'stop', '-t', '10', container], check=True, timeout=25, stdout=subprocess.DEVNULL)
            if process:
                process.wait(timeout=20)
            result['container_state'] = json.loads(subprocess.check_output(['docker', 'inspect', container], text=True, timeout=10))[0]['State']
        if counters:
            try:
                counters.close()
            except BaseException as error:
                result.update(passed=False, counter_error=str(error))
        if sampler:
            sampler.close()
        if container:
            subprocess.run(['docker', 'rm', container], check=True, timeout=15, stdout=subprocess.DEVNULL)
        result['closed'] = True
        result['wall_seconds'] = time.monotonic() - begun
        write(output / 'controller.json', result)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output.resolve()))
