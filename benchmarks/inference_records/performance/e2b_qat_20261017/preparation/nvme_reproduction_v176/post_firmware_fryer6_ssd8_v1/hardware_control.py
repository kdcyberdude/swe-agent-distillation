"""User-authorized, time-bounded hardware controls before SSD firmware changes."""
import argparse
import contextlib
import hashlib
import json
import math
import re
import selectors
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / 'training_perf'))
import gpu_queue
import sensor_source as sensor

FRYER_TAG = 'nvidia/cuda:12.8.0-runtime-ubuntu24.04'
FRYER_BINARY = Path('/home/kd/.cargo/bin/gpu-fryer')
INDICES = list(range(6))


def guard(sample):
    for key in ('v3v3', 'v5', 'v12', 'cpu_c', 'dimm_a1_c', 'tctl_c'):
        if not math.isfinite(sample[key]):
            return 'invalid sensor: ' + key
    # Expanded diagnostic thresholds are not acceptable operating specifications.
    # Preserve smaller nominal-tolerance excursions as warnings, not silent passes.
    for key, lower, upper in [('v3v3', 3.05, 3.465), ('v5', 4.5, 5.25), ('v12', 11.4, 12.6)]:
        if not lower <= sample[key] <= upper:
            return 'voltage hard stop: ' + key
    if max(sample['cpu_c'], sample['tctl_c']) >= 90 or sample['dimm_a1_c'] >= 78:
        return 'CPU/DIMM temperature stop'
    if sample['nvme_states'] != ['live', 'live']:
        return 'NVMe controller not live'
    if not sample['nvme_c'] or max(sample['nvme_c']) >= 70:
        return 'SSD temperature stop'
    if len(sample['gpus']) != 6 or {g['uuid'] for g in sample['gpus']} != {gpu_queue.UUIDS[i] for i in INDICES}:
        return 'GPU identity mismatch'
    if any(not math.isfinite(g['temperature_c']) or g['temperature_c'] >= 83 for g in sample['gpus']):
        return 'GPU temperature stop'


def warnings(sample):
    return [key for key, low, high in [('v3v3', 3.135, 3.465), ('v5', 4.75, 5.25), ('v12', 11.4, 12.6)]
            if not low <= sample[key] <= high]


def cpu_stat():
    return {row.split()[0]: list(map(int, row.split()[1:9]))
            for row in Path('/proc/stat').read_text().splitlines() if re.match(r'^cpu(?:\d+)? ', row)}


def cpu_delta(before, after):
    result = {}
    for key, now in after.items():
        changes = [a - b for a, b in zip(now, before[key])]
        total = sum(changes)
        result[key] = {'busy_percent': 100 * (total - changes[3] - changes[4]) / total if total else 0,
                       'iowait_percent': 100 * changes[4] / total if total else 0}
    return result


def gpu_sample():
    fields = 'uuid,power.draw,power.limit,temperature.gpu,utilization.gpu,utilization.memory,memory.used'
    output = subprocess.check_output(['nvidia-smi', '-i', ','.join(gpu_queue.UUIDS[i] for i in INDICES),
        '--query-gpu=' + fields, '--format=csv,noheader,nounits'], text=True, timeout=3)
    keys = ['uuid', 'power_w', 'power_limit_w', 'temperature_c', 'utilization_percent', 'memory_utilization_percent', 'memory_mib']
    return [dict(zip(keys, [values[0]] + [float(v) for v in values[1:]]))
            for line in output.splitlines() if (values := [v.strip() for v in line.split(',')])]


def load_commands(stage, label, seconds, fryer_image):
    commands = []
    if stage in ('fryer', 'combined', 'fryer_ssd'):
        for index in INDICES:
            uuid = gpu_queue.UUIDS[index]
            name = f'nvme-v176-{label}-gpu{index}'
            command = ['docker', 'run', '--rm', '--pull', 'never', '--name', name,
                '--network', 'none', '--read-only', '--cap-drop', 'ALL',
                '--security-opt', 'no-new-privileges', '--memory', '2g', '--memory-swap', '2g',
                '--pids-limit', '64', '--cpus', '1', '--cpuset-cpus', '44,45',
                '--tmpfs', '/tmp:size=64m', '--env', 'TOKIO_WORKER_THREADS=2',
                '--mount', f'type=bind,src={FRYER_BINARY},dst=/diag/gpu-fryer,readonly',
                '--entrypoint', '/diag/gpu-fryer', '--gpus', 'device=' + uuid,
                fryer_image, str(seconds), '--use-bf16', 'true',
                '--tolerate-software-throttling']
            commands.append((name, command))
    if stage in ('cpu', 'combined'):
        name = f'nvme-v176-{label}-cpu'
        command = sensor.BASE + ['--name', name, '--cpus', '46', '--cpuset-cpus', '0-45',
            '--tmpfs', '/tmp:size=16m', '--mount',
            'type=bind,src=/usr/bin/stress-ng,dst=/host-tools/stress-ng,readonly'] + sensor.LIBS + [
            '--entrypoint', sensor.LOADER[0], sensor.IMAGE] + sensor.LOADER[1:] + [
            '/host-tools/stress-ng', '--cpu', '46', '--cpu-method', 'sqrt', '--cpu-load', '100',
            '--verify', '--timeout', str(seconds) + 's', '--temp-path', '/tmp', '--metrics-brief']
        commands.append((name, command))
    if stage in ('ssd', 'fryer_ssd'):
        name = f'nvme-v176-{label}-ssd'
        command = sensor.BASE + ['--name', name, '--cpus', '4', '--cpuset-cpus', '26-29',
            '--device', '/dev/nvme0n1:/dev/nvme0n1:r', '--mount',
            f'type=bind,src={HERE},dst=/diag,readonly', '--entrypoint', '/usr/bin/python3',
            sensor.IMAGE, '-B', '/diag/ssd_read.py', str(seconds)]
        commands.append((name, command))
    return commands


def run(stage, label, seconds):
    out = HERE / label
    out.mkdir(exist_ok=False)
    for filename in ('hardware_control.py', 'sensor_source.py', 'ssd_read.py'):
        (out / filename).write_bytes((HERE / filename).read_bytes())
    image = ({'Id': None, 'RepoDigests': []} if stage in ('cpu', 'ssd') else
             json.loads(subprocess.check_output(['docker', 'image', 'inspect', FRYER_TAG]))[0])
    monitor_name = f'nvme-v176-{label}-monitor'
    command = sensor.BASE + ['--name', monitor_name, '--cpus', '1', '--cpuset-cpus', '46,47',
        '--device', '/dev/ipmi0:/dev/ipmi0:rw', '--mount',
        'type=bind,src=/usr/bin/ipmitool,dst=/host-tools/ipmitool,readonly', '--mount',
        'type=bind,src=/sys,dst=/host-sys,readonly', '--mount',
        f'type=bind,src={HERE},dst=/diag,readonly'] + sensor.LIBS + [
        '--entrypoint', '/usr/bin/python3', sensor.IMAGE, '-B', '/diag/sensor_source.py', 'monitor']
    loads = load_commands(stage, label, seconds, image['Id'])
    plan = {'stage': stage, 'label': label, 'start_unix': time.time(), 'seconds': seconds,
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'gpus': {i: gpu_queue.UUIDS[i] for i in INDICES}, 'excluded_gpu': 6,
        'fryer_image': image['Id'], 'fryer_digests': image.get('RepoDigests'),
        'fryer_binary_sha256': hashlib.sha256(FRYER_BINARY.read_bytes()).hexdigest(),
        'fryer_version': '1.0.0; installed binary with CUDA 12.8.3.14 cuBLAS runtime',
        'monitor_command': command, 'load_commands': loads, 'outer_seconds': 95,
        'decision': 'Test hardware demand without vLLM before any firmware update. User authorized maximum-load controls.',
        'limits': '46 CPU workers leave logical CPUs46/47 for monitoring. CPU-only and combined exceed normal queue CPU budget under explicit maximum-load diagnostic authorization.',
        'voltage_policy': 'Nominal-tolerance excursions are retained warnings. Hard stops: 3.3V<3.05, 5V<4.5, 12V<11.4; these are diagnostic abort thresholds, not a claim of acceptable voltage.',
        'source_sha256': {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                          for f in ('hardware_control.py', 'sensor_source.py', 'ssd_read.py')}}
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    reason, loaded, completed = None, None, None
    children, samples = [], []
    with contextlib.ExitStack() as stack:
        fds = stack.enter_context(gpu_queue.reservation(gpu_queue.LAB, INDICES))
        admission = gpu_queue.sample(gpu_queue.LAB)
        (out / 'admission.json').write_text(json.dumps(admission, indent=2) + '\n')
        if admission['active_lab_jobs'] or any('C' in owner['type'] for g in admission['gpus'].values() for owner in g['owners']):
            raise RuntimeError('Compute ownership blocks admission')
        sample_log = stack.enter_context((out / 'samples.jsonl').open('x'))
        kernel_log = stack.enter_context((out / 'kernel.jsonl').open('x'))
        monitor_log = stack.enter_context((out / 'monitor.stderr').open('x'))
        monitor = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=monitor_log, text=True, bufsize=1)
        journal = subprocess.Popen(['journalctl', '-k', '-b', '-f', '-n', '0', '-o', 'json'],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        selector = selectors.DefaultSelector()
        selector.register(monitor.stdout, selectors.EVENT_READ, 'sensor')
        selector.register(journal.stdout, selectors.EVENT_READ, 'kernel')
        last_sensor, previous_cpu = time.time(), cpu_stat()
        try:
            while time.time() - plan['start_unix'] < 95:
                for key, _ in selector.select(timeout=.5):
                    line = key.fileobj.readline()
                    if not line:
                        raise RuntimeError(key.data + ' stream closed')
                    if key.data == 'kernel':
                        kernel_log.write(line); kernel_log.flush()
                        message = json.loads(line).get('MESSAGE', '')
                        if sensor.ERROR.search(message):
                            reason = 'kernel: ' + message
                            break
                        continue
                    sample = json.loads(line)
                    sample['gpus'] = gpu_sample()
                    now_cpu = cpu_stat()
                    sample['cpu_utilization'] = cpu_delta(previous_cpu, now_cpu)
                    previous_cpu = now_cpu
                    sample['disk_stats'] = {name: (Path('/sys/class/block') / name / 'stat').read_text().strip()
                                            for name in ('nvme0n1', 'nvme1n1')}
                    sample['phase'] = 'baseline' if loaded is None else 'cooldown' if completed else 'load'
                    sample['voltage_warnings'] = warnings(sample)
                    sample['host_received_unix'] = time.time()
                    sample_log.write(json.dumps(sample) + '\n'); sample_log.flush()
                    samples.append(sample)
                    last_sensor = time.time()
                    reason = guard(sample)
                    if reason:
                        break
                if reason:
                    break
                if time.time() - last_sensor > 3:
                    raise RuntimeError('Sensor stale for three seconds')
                if loaded is None and time.time() - plan['start_unix'] >= 12 and len(samples) >= 5:
                    for name, argv in loads:
                        log = stack.enter_context((out / (name + '.log')).open('x'))
                        children.append(subprocess.Popen(argv, stdout=log, stderr=log, pass_fds=fds))
                    loaded = time.time()
                    print(json.dumps({'event': 'loads_started', 'stage': stage, 'unix': loaded}), flush=True)
                if children and any(p.poll() not in (None, 0) for p in children):
                    reason = 'load failed: ' + str([p.poll() for p in children])
                    break
                if children and all(p.poll() is not None for p in children) and completed is None:
                    completed = time.time()
                if completed and time.time() - completed >= 10:
                    break
            else:
                reason = 'independent 95-second deadline'
        except Exception as exc:
            reason = type(exc).__name__ + ': ' + str(exc)
        finally:
            for name in [name for name, _ in loads] + [monitor_name]:
                subprocess.run(['docker', 'kill', name], capture_output=True, timeout=5)
            for p in children + [monitor, journal]:
                if p.poll() is None:
                    p.terminate()
                p.wait(timeout=5)
            selector.close()
    result = dict(plan, stop=reason, end_unix=time.time(), loaded_unix=loaded,
                  completed_unix=completed, load_exit_codes=[p.returncode for p in children],
                  samples=len(samples), phases={})
    for phase in ('baseline', 'load', 'cooldown'):
        rows = [s for s in samples if s['phase'] == phase]
        if rows:
            result['phases'][phase] = {key: {'min': min(s[key] for s in rows), 'max': max(s[key] for s in rows)}
                                      for key in ('v3v3', 'v5', 'v12', 'cpu_c', 'dimm_a1_c', 'tctl_c')}
            result['phases'][phase]['max_total_gpu_w'] = max(sum(g['power_w'] for g in s['gpus']) for s in rows)
            result['phases'][phase]['max_cpu_busy_percent'] = max(s['cpu_utilization']['cpu']['busy_percent'] for s in rows)
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'stop': reason, 'samples': len(samples), 'phases': result['phases']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['fryer', 'cpu', 'combined', 'ssd', 'fryer_ssd'])
    parser.add_argument('--label', required=True)
    parser.add_argument('--seconds', type=int, choices=[30, 60], default=60)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9_-]+', args.label):
        parser.error('Use a new plain run label')
    run(args.stage, args.label, args.seconds)
