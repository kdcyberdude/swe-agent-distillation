"""Bounded hardware fault isolation; all block devices exposed read-only."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
BASE = ['docker', 'run', '--rm', '--pull', 'never', '--network', 'none', '--read-only',
        '--memory', '512m', '--memory-swap', '512m', '--pids-limit', '64',
        '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges']
LIBS = ['--mount', 'type=bind,src=/lib/x86_64-linux-gnu,dst=/host-libs,readonly']
LOADER = ['/host-libs/ld-linux-x86-64.so.2', '--library-path', '/host-libs']
ERROR = re.compile(r'nvme.*(timeout|controller is down|reset|error|Disabling)|I/O error|EXT4-fs error|Hardware Error|NVRM: Xid', re.I)
GPU_UUIDS = {
    'gpu0': 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
    'gpu2': 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445',
    'gpu3': 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'gpu4': 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c',
    'gpu3ssd': 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
}

def guard(sample):
    for key in ('v3v3', 'v12', 'v5', 'cpu_c', 'dimm_a1_c'):
        if not math.isfinite(sample[key]):
            return 'invalid sensor: ' + key
    if not 3.14 <= sample['v3v3'] <= 3.465:
        return '3.3 V outside early-stop range'
    if not 11.4 <= sample['v12'] <= 12.6:
        return '12 V outside early-stop range'
    if not 4.75 <= sample['v5'] <= 5.25:
        return '5 V outside early-stop range'
    if not 0 < sample['cpu_c'] < 90 or sample.get('tctl_c', 0) >= 90 or not 0 < sample['dimm_a1_c'] < 78:
        return 'CPU/DIMM temperature stop'
    if sample['nvme_states'] != ['live', 'live']:
        return 'NVMe controller not live'
    if not sample['nvme_c'] or max(sample['nvme_c']) >= 70:
        return 'SSD temperature stop'
    if sample.get('gpu_temp_c', 0) >= 80:
        return 'GPU temperature stop'

def monitor():
    ipmi = LOADER + ['/host-tools/ipmitool', '-I', 'open', 'raw', '0x04', '0x2d']
    # Linear scales match this board's retained SDR and sensor readings.
    sensors = {'v3v3': (0x26, .016), 'v12': (0x24, .060), 'v5': (0x25, .024),
               'cpu_c': (0x01, 1), 'dimm_a1_c': (0x04, 1)}
    deadline = time.monotonic() + 1600
    while time.monotonic() < deadline:
        sample = {'unix': time.time()}
        for name, (sensor, scale) in sensors.items():
            result = subprocess.run(ipmi + [hex(sensor)], capture_output=True, text=True, timeout=2, check=True)
            raw = bytes.fromhex(result.stdout)
            if len(raw) < 3 or raw[1] & 0x20:
                raise RuntimeError('BMC sensor unavailable: ' + name)
            sample[name] = round(raw[0] * scale, 4)
            sample[name + '_raw'] = raw.hex()
        sample['nvme_states'] = [(Path('/host-sys/class/nvme') / dev / 'state').read_text().strip()
                                  for dev in ('nvme0', 'nvme1')]
        sample['nvme_c'] = []
        sample['hwmon'] = {}
        for hw in Path('/host-sys/class/hwmon').glob('hwmon*'):
            name = (hw / 'name').read_text().strip()
            if name == 'nvme':
                sample['nvme_c'].extend(int(p.read_text()) / 1000 for p in hw.glob('temp*_input'))
            elif name == 'nct6798':
                sample['hwmon'][name] = {p.name: int(p.read_text()) for p in hw.glob('in*_input')}
            elif name == 'k10temp':
                sample['tctl_c'] = int((hw / 'temp1_input').read_text()) / 1000
        sample['sample_end_unix'] = time.time()
        print(json.dumps(sample), flush=True)
        time.sleep(.25)

def load_command(kind, name):
    if kind in ('ssd', 'ssdroot'):
        device = 'nvme0n1' if kind == 'ssd' else 'nvme1n1'
        return BASE + ['--name', name, '--cpus', '1', '--cpuset-cpus', '26',
            '--device', f'/dev/{device}:/dev/{device}:r', '--entrypoint', '/usr/bin/timeout',
            IMAGE, '-k', '2', '30', '/bin/dd', 'if=/dev/' + device, 'of=/dev/null',
            'bs=4M', 'count=131072', 'iflag=direct', 'status=progress']
    if kind in GPU_UUIDS:
        base = [x if x != '512m' else '2g' for x in BASE]
        if kind == 'gpu3ssd':
            base += ['--device', '/dev/nvme0n1:/dev/nvme0n1:r', '--env', 'DIAG_READ_NVME=1']
        return base + ['--name', name, '--cpus', '2', '--cpuset-cpus', '26,27',
            '--tmpfs', '/tmp:size=64m', '--gpus', 'device=' + GPU_UUIDS[kind],
            '--env', 'OMP_NUM_THREADS=1', '--env', 'CUDA_VISIBLE_DEVICES=' + GPU_UUIDS[kind],
            '--mount', f'type=bind,src={HERE},dst=/diag,readonly',
            '--entrypoint', '/usr/bin/timeout', IMAGE, '-k', '2', '33',
            '/usr/bin/python3', '-B', '/diag/gpu_load.py']
    count = int(kind.removeprefix('cpu'))
    if count not in (2, 8, 24):
        raise ValueError('Unsupported bounded CPU stage')
    return BASE + ['--name', name, '--cpus', str(count), '--cpuset-cpus', '0-' + str(count - 1),
        '--tmpfs', '/tmp:size=16m',
        '--mount', 'type=bind,src=/usr/bin/stress-ng,dst=/host-tools/stress-ng,readonly'] + LIBS + [
        '--entrypoint', LOADER[0], IMAGE] + LOADER[1:] + ['/host-tools/stress-ng', '--cpu', str(count),
        '--cpu-method', 'sqrt', '--cpu-load', '100', '--timeout', '30s', '--temp-path', '/tmp', '--metrics-brief']

def run(kind, label):
    out = HERE / label
    out.mkdir(exist_ok=False)
    (out / 'source.py').write_bytes(Path(__file__).read_bytes())
    name = 'gemma-nvme-diag-' + label
    monitor_name = name + '-monitor'
    command = BASE + ['--name', monitor_name, '--cpus', '1', '--cpuset-cpus', '30',
        '--device', '/dev/ipmi0:/dev/ipmi0:rw', '--mount',
        'type=bind,src=/usr/bin/ipmitool,dst=/host-tools/ipmitool,readonly', '--mount',
        'type=bind,src=/sys,dst=/host-sys,readonly', '--mount',
        f'type=bind,src={HERE},dst=/diag,readonly'] + LIBS + [
        '--entrypoint', '/usr/bin/python3', IMAGE, '-B', '/diag/reproduce.py', 'monitor']
    load_argv = load_command(kind, name)
    start = time.time()
    metadata = {'start_unix': start, 'kind': kind, 'label': label, 'monitor_command': command,
                'load_command': load_argv, 'load_seconds_limit': 30, 'total_seconds_limit': 70,
                'decision': 'Isolate SSD read vs CPU demand with early voltage/thermal/storage aborts.',
                'source_sha256': __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    (out / 'plan.json').write_text(json.dumps(metadata, indent=2) + '\n')
    reason, load, loaded_at, stopped_at = None, None, None, None
    samples = []
    with contextlib.ExitStack() as stack:
        reservation_fds = ()
        if kind in GPU_UUIDS:
            sys.path.insert(0, str(HERE.parents[4] / 'training_perf'))
            import gpu_queue
            index = int(kind[3])
            reservation_fds = stack.enter_context(gpu_queue.reservation(gpu_queue.LAB, [index]))
            admission = gpu_queue.sample(gpu_queue.LAB)
            gpu = admission['gpus'][index]
            if admission['active_lab_jobs'] or gpu['uuid'] != GPU_UUIDS[kind] or any('C' in owner['type'] for owner in gpu['owners']):
                raise RuntimeError('GPU admission blocked by actual ownership')
            (out / 'admission.json').write_text(json.dumps(admission, indent=2) + '\n')
            (out / 'gpu_load.py').write_bytes((HERE / 'gpu_load.py').read_bytes())
        log = stack.enter_context((out / 'samples.jsonl').open('x'))
        kernel_log = stack.enter_context((out / 'kernel.jsonl').open('x'))
        monitor_err = stack.enter_context((out / 'monitor.stderr').open('x'))
        load_log = stack.enter_context((out / 'load.log').open('x'))
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=monitor_err, text=True, bufsize=1)
        journal = subprocess.Popen(['journalctl', '-k', '-b', '-f', '-n', '0', '-o', 'json'],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ, 'sensor')
        selector.register(journal.stdout, selectors.EVENT_READ, 'kernel')
        last_sensor = time.time()
        try:
            while time.time() - start < 70:
                for key, _ in selector.select(timeout=1):
                    line = key.fileobj.readline()
                    if not line:
                        raise RuntimeError(key.data + ' reader stopped')
                    if key.data == 'kernel':
                        kernel_log.write(line); kernel_log.flush()
                        message = json.loads(line).get('MESSAGE', '')
                        if ERROR.search(message):
                            reason = 'kernel: ' + message
                            break
                        continue
                    sample = json.loads(line)
                    if kind in GPU_UUIDS:
                        telemetry = subprocess.check_output(['nvidia-smi', '-i', GPU_UUIDS[kind],
                            '--query-gpu=power.draw,temperature.gpu,memory.used', '--format=csv,noheader,nounits'],
                            text=True, timeout=2).strip().split(',')
                        sample.update(gpu_power_w=float(telemetry[0]), gpu_temp_c=float(telemetry[1]), gpu_memory_mib=float(telemetry[2]))
                    sample['phase'] = 'baseline' if loaded_at is None else 'cooldown' if stopped_at else 'load'
                    last_sensor = time.time()
                    log.write(json.dumps(sample) + '\n'); log.flush()
                    samples.append(sample)
                    reason = guard(sample)
                    if reason:
                        break
                if reason:
                    break
                if time.time() - last_sensor > 3:
                    raise RuntimeError('telemetry stale for 3 seconds')
                if loaded_at is None and time.time() - start >= 12 and len(samples) >= 5:
                    load = subprocess.Popen(load_argv, stdout=load_log, stderr=load_log, pass_fds=reservation_fds)
                    loaded_at = time.time()
                    print('load_started', kind, flush=True)
                if load is not None and load.poll() is not None and stopped_at is None:
                    stopped_at = time.time()
                    if load.returncode not in ((0, 124) if kind in ('ssd', 'ssdroot') else (0,)):
                        reason = 'load failed: exit ' + str(load.returncode)
                        break
                if loaded_at and not stopped_at and time.time() - loaded_at > 35:
                    raise RuntimeError('load exceeded independent time bound')
                if stopped_at and time.time() - stopped_at >= 15:
                    break
        except Exception as exc:
            reason = type(exc).__name__ + ': ' + str(exc)
        finally:
            # Stop only this invocation's named containers, even after client failure.
            for container in (name, monitor_name):
                subprocess.run(['docker', 'kill', container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            for child in (load, proc, journal):
                if child is not None:
                    if child.poll() is None:
                        child.terminate()
                    child.wait(timeout=5)
            selector.close()
    summary = dict(metadata, end_unix=time.time(), stopped_reason=reason, loaded_at=loaded_at,
                   stopped_at=stopped_at, sample_count=len(samples), phases={})
    for phase in ('baseline', 'load', 'cooldown'):
        rows = [s for s in samples if s['phase'] == phase]
        if rows:
            summary['phases'][phase] = {key: {'min': min(s[key] for s in rows), 'max': max(s[key] for s in rows)}
                for key in ('v3v3', 'v12', 'v5', 'cpu_c', 'dimm_a1_c')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'label': label, 'stop': reason, 'samples': len(samples), 'phases': summary['phases']}), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['monitor', 'ssd', 'ssdroot', 'cpu2', 'cpu8', 'cpu24', *GPU_UUIDS])
    parser.add_argument('--label')
    args = parser.parse_args()
    if args.kind == 'monitor':
        monitor()
    else:
        if not args.label or not re.fullmatch(r'[a-z0-9_-]+', args.label):
            parser.error('Use a unique plain label')
        run(args.kind, args.label)
