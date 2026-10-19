"""Compare the original native vLLM command with and without custom hooks."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import time
import hardware_control as hardware

HERE = Path(__file__).resolve().parent
ARTIFACT = Path('/alex/gemma_swe_artifacts/hardware_diagnostics/nvme_reproduction_20261018_v176')
PREVIOUS = HERE.parent / 'native_mmap_local2d_setup8_b128_w480_m120_v165'
HOOKS = ['inference_adk_qat_scheduler.py', 'inference_adk_qat_mmap_scheduler.py',
         'inference_adk_qat_local2d.py', 'inference_adk_flops.py']


def server_arguments(original, mode):
    command = list(original)
    if mode == 'stock':
        for flag in ['--scheduler-cls', '--worker-extension-cls']:
            index = command.index(flag)
            del command[index:index + 2]
    return command


def seed_cache(runtime):
    spec = json.loads((PREVIOUS / 'run_spec.json').read_text())
    source = Path(spec['compile_cache']['directory'])
    raw = (source / 'manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == spec['compile_cache']['manifest_sha256']
    manifest = json.loads(raw)
    assert manifest['image_id'] == spec['image_id']
    for row in manifest['files']:
        relative = Path(row['relative'])
        assert not relative.is_absolute() and '..' not in relative.parts
        path = source / relative
        data = path.read_bytes()
        assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
        target = runtime / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return {'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'files': len(manifest['files']),
            'bytes': sum(row['bytes'] for row in manifest['files'])}


def run(mode, label, seconds=120, gpu4_power_limit=None):
    if seconds not in (120, 600) or gpu4_power_limit not in (None, 350):
        raise ValueError("Only declared diagnostic bounds are supported")
    assert json.loads((HERE / 'model_verification.json').read_text())['all_match']
    out, runtime = HERE / label, ARTIFACT / label
    out.mkdir(exist_ok=False)
    runtime.mkdir(exist_ok=False)
    config = json.loads((HERE / 'original_server_config.json').read_text())
    names = [f'nvme-v176-{label}-server', f'nvme-v176-{label}-monitor']
    for name in ('vllm_control.py', 'vllm_client.py', 'hardware_control.py', 'sensor_source.py', 'long_sensor_source.py'):
        shutil.copy2(HERE / name, out / name)
    hooks = out / 'hook_sources'
    hooks.mkdir()
    for name in HOOKS:
        shutil.copy2(PREVIOUS / 'prepared_sources' / name, hooks / name)
    uuids = ','.join(hardware.gpu_queue.UUIDS[i] for i in hardware.INDICES)
    command = ['docker', 'run', '--rm', '--pull', 'never', '--name', names[0], '--network', 'none',
        '--user', f'{os.getuid()}:{os.getgid()}', '--env', 'HOME=/kaggle/working/home',
        '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--cpus', '24',
        '--cpuset-cpus', '0-23', '--memory', '188g', '--memory-swap', '188g', '--shm-size', '16g',
        '--pids-limit', '2048', '--ulimit', 'nofile=65536:65536', '--gpus', '"device=' + uuids + '"',
        '--env', 'CUDA_VISIBLE_DEVICES=' + uuids, '--env', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
        '--env', 'DIAGNOSTIC_SECONDS=' + str(seconds), '--env', 'HF_HUB_OFFLINE=1', '--env', 'TRANSFORMERS_OFFLINE=1', '--env', 'VLLM_HOST_IP=127.0.0.1',
        '--env', 'TMPDIR=/kaggle/working/tmp', '--env', 'HF_HOME=/kaggle/working/cache/huggingface',
        '--env', 'VLLM_CACHE_ROOT=/kaggle/working/cache/vllm', '--env', 'TRITON_CACHE_DIR=/kaggle/working/cache/triton',
        '--env', 'CUDA_CACHE_PATH=/kaggle/working/cache/cuda', '--env', 'OMP_NUM_THREADS=1',
        '--mount', f'type=bind,src={config["model_dir"]},dst=/model,readonly',
        '--mount', f'type=bind,src={runtime},dst=/kaggle/working',
        '--mount', f'type=bind,src={out},dst=/evidence',
        '--mount', f'type=bind,src={hooks},dst=/reproduction,readonly',
        '--env', 'PYTHONPATH=/reproduction', '--entrypoint', '/usr/bin/python3', config['serving_image_id']]
    command += server_arguments(config['server_command'], mode)[1:]
    monitor_command = hardware.sensor.BASE + ['--name', names[1], '--cpus', '1', '--cpuset-cpus', '46,47',
        '--device', '/dev/ipmi0:/dev/ipmi0:rw', '--mount',
        'type=bind,src=/usr/bin/ipmitool,dst=/host-tools/ipmitool,readonly', '--mount',
        'type=bind,src=/sys,dst=/host-sys,readonly', '--mount',
        f'type=bind,src={out},dst=/diag,readonly'] + hardware.sensor.LIBS + [
        '--entrypoint', '/usr/bin/python3', hardware.sensor.IMAGE, '-B', '/diag/long_sensor_source.py', 'monitor']
    plan = dict(mode=mode, label=label, runtime=str(runtime), server_command=command,
        monitor_command=monitor_command, total_seconds_limit=900, inference_seconds=seconds, gpu4_power_limit_w=gpu4_power_limit,
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        distinction='Original vLLM settings; synthetic 8192-token/512-output requests, no ADK tools or grading. Stock removes only scheduler and attention hook flags.',
        source_sha256={str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in out.rglob('*.py')})
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    reason, started, client_started, server = None, None, None, None
    children, samples = [], []
    with contextlib.ExitStack() as stack:
        fds = stack.enter_context(hardware.gpu_queue.reservation(hardware.gpu_queue.LAB, hardware.INDICES))
        admission = hardware.gpu_queue.sample(hardware.gpu_queue.LAB)
        (out / 'admission.json').write_text(json.dumps(admission, indent=2) + '\n')
        if admission['active_lab_jobs'] or any('C' in owner['type'] for gpu in admission['gpus'].values() for owner in gpu['owners']):
            raise RuntimeError('Compute ownership blocks admission')
        if gpu4_power_limit is not None:
            uuid = hardware.gpu_queue.UUIDS[4]
            previous_limit = next(g['power_limit_w'] for g in hardware.gpu_sample() if g['uuid'] == uuid)
            def set_power_limit(watts):
                argv = hardware.sensor.BASE + ['--cpus', '1', '--gpus', 'device=' + uuid,
                    '--cap-add', 'SYS_ADMIN', '--entrypoint', 'nvidia-smi', hardware.sensor.IMAGE,
                    '-i', uuid, '-pl', str(watts)]
                result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
                with (out / 'power_limit_changes.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(unix=time.time(), command=argv, returncode=result.returncode,
                                                 stdout=result.stdout, stderr=result.stderr)) + '\n')
                result.check_returncode()
            stack.callback(set_power_limit, previous_limit)
            set_power_limit(gpu4_power_limit)
        cache = seed_cache(runtime)
        (out / 'cache_seed.json').write_text(json.dumps(cache, indent=2) + '\n')
        (runtime / 'tmp').mkdir(exist_ok=True)
        (runtime / 'home').mkdir(exist_ok=True)
        streams = {name: stack.enter_context((out / name).open('x')) for name in
                   ['samples.jsonl', 'kernel.jsonl', 'server.log', 'client.log', 'monitor.stderr']}
        monitor = subprocess.Popen(monitor_command, stdout=subprocess.PIPE, stderr=streams['monitor.stderr'], text=True, bufsize=1)
        journal = subprocess.Popen(['journalctl', '-k', '-b', '-f', '-n', '0', '-o', 'json'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        children = [monitor, journal]
        selector = selectors.DefaultSelector()
        selector.register(monitor.stdout, selectors.EVENT_READ, 'sensor')
        selector.register(journal.stdout, selectors.EVENT_READ, 'kernel')
        origin = last_sensor = time.time()
        previous_cpu = hardware.cpu_stat()
        client = None
        try:
            while time.time() - origin < 900:
                for key, _ in selector.select(timeout=.5):
                    line = key.fileobj.readline()
                    if not line:
                        raise RuntimeError(key.data + ' stream closed')
                    if key.data == 'kernel':
                        streams['kernel.jsonl'].write(line); streams['kernel.jsonl'].flush()
                        message = json.loads(line).get('MESSAGE', '')
                        if hardware.sensor.ERROR.search(message):
                            reason = 'kernel: ' + message
                            break
                        continue
                    sample = json.loads(line)
                    sample['gpus'] = hardware.gpu_sample()
                    now_cpu = hardware.cpu_stat()
                    sample['cpu_utilization'] = hardware.cpu_delta(previous_cpu, now_cpu)
                    previous_cpu = now_cpu
                    sample['disk_stats'] = {name: (Path('/sys/class/block') / name / 'stat').read_text().strip()
                                            for name in ('nvme0n1', 'nvme1n1')}
                    sample['phase'] = 'inference' if (out / 'ready.json').exists() else 'startup' if started else 'baseline'
                    sample['voltage_warnings'] = hardware.warnings(sample)
                    streams['samples.jsonl'].write(json.dumps(sample) + '\n'); streams['samples.jsonl'].flush()
                    samples.append(sample)
                    last_sensor = time.time()
                    reason = hardware.guard(sample)
                    if reason:
                        break
                if reason:
                    break
                if time.time() - last_sensor > 3:
                    raise RuntimeError('Sensor stale for three seconds')
                if started is None and time.time() - origin >= 12 and len(samples) >= 5:
                    server = subprocess.Popen(command, stdout=streams['server.log'], stderr=subprocess.STDOUT, pass_fds=fds)
                    children.append(server)
                    started = time.time()
                    print(json.dumps({'event': 'server_started', 'mode': mode, 'unix': started}), flush=True)
                if started and not client_started and time.time() - started >= 3:
                    client = subprocess.Popen(['docker', 'exec', names[0], '/usr/bin/python3', '-B', '/evidence/vllm_client.py'],
                        stdout=streams['client.log'], stderr=subprocess.STDOUT)
                    children.append(client)
                    client_started = time.time()
                if server is not None and server.poll() is not None:
                    reason = 'server exited: ' + str(server.returncode)
                    break
                if client is not None and client.poll() is not None:
                    if client.returncode:
                        reason = 'client exited: ' + str(client.returncode)
                    break
            else:
                reason = 'independent 900-second deadline'
        except Exception as exc:
            reason = type(exc).__name__ + ': ' + str(exc)
        finally:
            for name in names:
                subprocess.run(['docker', 'kill', name], capture_output=True, timeout=10)
            for process in children:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)
            selector.close()
    result = dict(plan, stop=reason, end_unix=time.time(), started_unix=started, samples=len(samples),
                  min_v3v3=min((s['v3v3'] for s in samples), default=None),
                  min_v5=min((s['v5'] for s in samples), default=None),
                  all_nvme_live=all(s['nvme_states'] == ['live', 'live'] for s in samples))
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['mode', 'stop', 'samples', 'min_v3v3', 'min_v5', 'all_nvme_live']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['stock', 'hooks'])
    parser.add_argument('--label', required=True)
    parser.add_argument('--seconds', type=int, choices=[120, 600], default=120)
    parser.add_argument('--gpu4-power-limit', type=int, choices=[350])
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9_-]+', args.label):
        parser.error('Use a new plain run label')
    run(args.mode, args.label, args.seconds, args.gpu4_power_limit)
