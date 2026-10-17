"""Exclusive six-GPU admission for an isolated E2B notebook SFT consumer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from protocol import sha, write

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import UUIDS, LAB, sample


def descendant(pid, ancestor):
    for _ in range(24):
        if pid == ancestor:
            return True
        try:
            pid = int(Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')', 1)[1].split()[1])
        except FileNotFoundError:
            return False
        if pid <= 1:
            return False
    return False


def run(plan, output):
    import shutil
    if shutil.disk_usage(output.parent).free < 8*2**30:
        raise ValueError('At least8GiB onAlex is required for retained outputs and counters')
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 5
    while not (output.parent / 'launch.json').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    launch = json.loads((output.parent / 'launch.json').read_text())
    if launch['pid'] != os.getpid() or launch['uuids'] != UUIDS or launch['gpus'] != list(range(6)):
        raise ValueError('Canonical exclusive GPUs0–5 queue admission required')
    for path, digest in plan['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Pinned source changed: ' + path)
    for path, digest in plan.get('counter_runtime_sha256', {}).items():
        if sha(path) != digest:
            raise ValueError('Pinned counter runtime changed: '+path)
    cores = sorted(os.sched_getaffinity(0))
    if plan.get('hardware_counters') and len(cores) != 26:
        raise ValueError('Counter admission requires24 trainer and2 collector cores')
    trainer_cores, collector_cores = cores[:24], cores[24:]
    consumer = output / 'consumer'
    consumer.mkdir()
    for name in ('cache', 'tmp'):
        (consumer / name).mkdir()
    command = ['docker', 'create', '--name', plan['label'], '--label', 'gemma-swe.small-sft-convergence=' + plan['label'],
        '--pull', 'never', '--runtime', 'runc', '--gpus', '"device=' + UUIDS[1] + '"',
        '--network', 'none', '--read-only', '--memory', '64g', '--memory-swap', '64g',
        '--cpus', '24', '--cpuset-cpus', ','.join(map(str, trainer_cores)),
        '--pids-limit', '1024', '--shm-size', '2g', '--cap-drop', 'ALL',
        '--user', f'{os.getuid()}:{os.getgid()}', '--group-add', str(os.getgid()),
        '--security-opt', 'no-new-privileges', '--log-driver', 'none',
        '--tmpfs', '/tmp:size=134217728,nosuid,nodev', '--workdir', '/output',
        '--mount', f'type=bind,source={consumer},target=/output',
        '--mount', f'type=bind,source={plan["runtime"]},target=/env,readonly',
        '--mount', f'type=bind,source={plan["source_dir"]},target=/input,readonly',
        '--mount', f'type=bind,source={plan["plan_path"]},target=/plan.json,readonly',
        '--mount', 'type=bind,source=/alex/gemma_swe_artifacts,target=/alex/gemma_swe_artifacts,readonly',
        '--mount', f'type=bind,source={ROOT},target={ROOT},readonly']
    environment = dict(CUDA_VISIBLE_DEVICES=UUIDS[1], NVIDIA_VISIBLE_DEVICES=UUIDS[1],
        NVIDIA_DRIVER_CAPABILITIES='compute,utility', PYTHONPATH='/input', OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HOME='/output/cache/hf',
        TMPDIR='/output/tmp', XDG_CACHE_HOME='/output/cache', TRITON_CACHE_DIR='/output/cache/triton',
        TORCHINDUCTOR_CACHE_DIR='/output/cache/inductor', UNSLOTH_COMPILE_LOCATION='/output/cache/unsloth',
        CUDA_CACHE_PATH='/output/cache/cuda', TORCHINDUCTOR_COMPILE_THREADS='1',
        UNSLOTH_COMPILE_THREADS='1', TOKENIZERS_PARALLELISM='false')
    for key, value in environment.items():
        command += ['-e', key + '=' + value]
    command += ['--entrypoint', '/usr/bin/timeout', plan['image'], '--signal=TERM', '--kill-after=10s',
        str(plan['worker_seconds']) + 's', '/env/venv/bin/python', '-B', '/input/worker.py',
        '--plan', '/plan.json', '--output', '/output/run']
    result = dict(passed=False, closed=False, reserved_gpu_uuids=UUIDS)
    container = process = sampler = collectors = None
    started = time.monotonic()
    try:
        container = subprocess.check_output(command, text=True, timeout=30).strip()
        from measured_telemetry import Sampler
        sampler = Sampler(output / 'telemetry.csv', UUIDS)
        if plan.get('hardware_counters'):
            from counters import Collectors
            collectors = Collectors(output, UUIDS, LAB, collector_cores)
        with (output / 'consumer.log').open('x') as log:
            process = subprocess.Popen(['docker', 'start', '-a', container], stdout=log, stderr=subprocess.STDOUT)
            request_index = 0
            while process.poll() is None:
                request = consumer / ('pm-request-'+str(request_index)+'.json')
                if collectors and request.exists():
                    operation = json.loads(request.read_text())
                    if operation['action'] == 'start':
                        root_pid = json.loads(subprocess.check_output(['docker', 'inspect', container], text=True))[0]['State']['Pid']
                        owners = []
                        snapshot = sample(LAB)
                        if snapshot['active_lab_jobs']:
                            raise ValueError('Competing lab job during PM admission')
                        for gpu in snapshot['gpus'].values():
                            for owner in gpu['owners']:
                                if owner['type'] != 'G' and not descendant(owner['pid'], root_pid):
                                    raise ValueError('Competing GPU owner during PM admission')
                                owners.append(owner['pid'])
                        collectors.start(operation['block'], sorted(set(owners)))
                    elif operation['action'] == 'stop':
                        result.setdefault('collector_exit_codes', []).append(collectors.stop())
                    else:
                        raise ValueError('Unknown PM rendezvous action')
                    write(consumer / ('pm-release-'+str(request_index)+'.json'), dict(action=operation['action'], passed=True))
                    request_index += 1
                if collectors:
                    collectors.check()
                if time.monotonic()-started > plan['worker_seconds']+30:
                    raise TimeoutError('SFT worker exceeded its inclusive bound')
                time.sleep(.1)
            result['exit_code'] = process.returncode
        record = consumer / 'run/result.json'
        if record.exists():
            worker = json.loads(record.read_text())
            result['worker_result'] = str(record)
            result['passed'] = result['exit_code'] == 0 and worker['passed'] and worker['closed']
            result['worker_error'] = worker.get('error')
        else:
            result['error'] = 'No worker result; first failure retained in consumer.log'
    except BaseException as error:
        result.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        if collectors:
            collectors.stop(failed=True)
        if container:
            state = json.loads(subprocess.check_output(['docker', 'inspect', container], text=True, timeout=10))[0]
            if state['Config']['Labels'].get('gemma-swe.small-sft-convergence') != plan['label']:
                raise RuntimeError('Owned container identity changed')
            if state['State']['Running']:
                subprocess.run(['docker', 'stop', '-t', '10', container], check=True, timeout=25,
                               stdout=subprocess.DEVNULL)
            if process:
                process.wait(timeout=20)
            subprocess.run(['docker', 'rm', container], check=True, timeout=15, stdout=subprocess.DEVNULL)
        if sampler:
            sampler.close()
        result.update(closed=True, wall_seconds=time.monotonic() - started)
        write(output / 'controller.json', result)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output.resolve()))
