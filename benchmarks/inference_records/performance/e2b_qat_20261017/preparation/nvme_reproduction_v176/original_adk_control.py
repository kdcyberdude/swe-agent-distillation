"""Bounded replay of V165's original ADK traffic after the SSD firmware update."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import socket
import subprocess
import time
import adk_hardware_source as hardware

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4].parent
ORIGINAL = HERE.parent / 'native_mmap_local2d_setup8_b128_w480_m120_v165'
RUNTIME = Path('/alex/gemma_swe_artifacts/hardware_diagnostics/nvme_reproduction_20261018_v176/post_firmware_original_adk_v1')
OUT = HERE / 'post_firmware_original_adk_v1'


def owned_containers():
    ids = subprocess.check_output(['docker', 'ps', '-q'], text=True, timeout=5).split()
    if not ids:
        return []
    containers = json.loads(subprocess.check_output(['docker', 'inspect', *ids], timeout=5))
    return [c['Id'] for c in containers if any(
        m.get('Source', '').startswith(str(RUNTIME) + '/') or
        m.get('Source', '').startswith(str(OUT) + '/') for m in c['Mounts'])]


def prepare():
    OUT.mkdir(exist_ok=False); RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME / 'prepared'
    shutil.copytree(ORIGINAL / 'prepared_sources', prepared)
    spec = json.loads((ORIGINAL / 'run_spec.json').read_text())
    job = json.loads((ORIGINAL / 'job.json').read_text())
    verified = {}
    for filename, expected in job['source_sha256'].items():
        path = Path(filename)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('Original source pin changed: ' + filename)
        verified[filename] = actual
    config_file = prepared / 'run-config.json'
    config = json.loads(config_file.read_text())
    state_source = Path(config['compaction_state_dir']) / 'state.json'
    state = RUNTIME / 'compaction_state'
    state.mkdir()
    if state_source.exists():
        shutil.copy2(state_source, state / 'state.json')
        shutil.copy2(state_source, OUT / 'compaction_state_initial.json')
    config['compaction_state_dir'] = str(state)
    config_file.write_text(json.dumps(config, indent=2) + '\n')
    spec['prepared'] = str(prepared)
    spec['records'] = str(OUT / 'retained')
    spec['prepared_sources_sha256']['run-config.json'] = hashlib.sha256(config_file.read_bytes()).hexdigest()
    spec['user_policy'] = 'V165 original ADK workload replay for storage diagnosis only. Original model, hooks, 768 actors, setup admission, sampling, 480s warmup and120s measurement. Only output and copied compaction-state paths change. Original GPU power limits; no performance promotion.'
    (OUT / 'run_spec.json').write_text(json.dumps(spec, indent=2) + '\n')
    (OUT / 'source_verification.json').write_text(json.dumps(verified, indent=2) + '\n')
    shutil.copytree(prepared, OUT / 'prepared_sources')
    for name in ['original_adk_control.py', 'adk_hardware_source.py', 'adk_sensor_source.py']:
        shutil.copy2(HERE / name, OUT / name)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', config['port']))
    return config


def run():
    reason = None
    process = None
    samples = []
    children = []
    with contextlib.ExitStack() as stack:
        fds = stack.enter_context(hardware.gpu_queue.reservation(hardware.gpu_queue.LAB, hardware.INDICES))
        admission = hardware.gpu_queue.sample(hardware.gpu_queue.LAB)
        if admission['active_lab_jobs'] or any('C' in p['type'] for g in admission['gpus'].values() for p in g['owners']):
            raise RuntimeError('Compute ownership blocks admission')
        config = prepare()
        (OUT / 'admission.json').write_text(json.dumps(admission, indent=2) + '\n')
        logs = {name: stack.enter_context((OUT / name).open('x')) for name in
                ['samples.jsonl', 'kernel.jsonl', 'workload.log', 'monitor.stderr']}
        monitor_name = 'nvme-v176-original-adk-monitor'
        monitor_command = hardware.sensor.BASE + ['--name', monitor_name, '--cpus', '1',
            '--cpuset-cpus', '46,47', '--device', '/dev/ipmi0:/dev/ipmi0:rw', '--mount',
            'type=bind,src=/usr/bin/ipmitool,dst=/host-tools/ipmitool,readonly', '--mount',
            'type=bind,src=/sys,dst=/host-sys,readonly', '--mount', f'type=bind,src={OUT},dst=/diag,readonly'] + hardware.sensor.LIBS + [
            '--entrypoint', '/usr/bin/python3', hardware.sensor.IMAGE, '-B', '/diag/adk_sensor_source.py', 'monitor']
        command = ['taskset', '-c', '0-23', str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
            '--spec', str(OUT / 'run_spec.json'), '--output', str(OUT / 'controller')]
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   CUDA_VISIBLE_DEVICES=','.join(hardware.gpu_queue.UUIDS[i] for i in range(6)),
                   PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        plan = dict(command=command, monitor_command=monitor_command, max_seconds=1500,
                    reason='Synthetic inference omits original ADK repository setup and filesystem churn. Replay the previous failing workload under hardware stop guards after firmware activation.',
                    cpu_temperature_policy='Stop at94C; AMD7965WX maximum95C. Previous synthetic test stopped at the earlier90C conservative guard. All other guards unchanged.',
                    cost='GPUs0-5 exclusively, original24CPU/188GiB container;480s warmup+120s measured,1500s independent deadline. GPU6 excluded. Original power limits.',
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        (OUT / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
        monitor = subprocess.Popen(monitor_command, stdout=subprocess.PIPE, stderr=logs['monitor.stderr'], text=True, bufsize=1)
        journal = subprocess.Popen(['journalctl', '-k', '-b', '-f', '-n', '0', '-o', 'json'], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, bufsize=1)
        children = [monitor, journal]
        selector = selectors.DefaultSelector()
        selector.register(monitor.stdout, selectors.EVENT_READ, 'sensor')
        selector.register(journal.stdout, selectors.EVENT_READ, 'kernel')
        origin = last_sensor = time.time()
        previous_cpu = hardware.cpu_stat()
        try:
            while time.time() - origin < 1500:
                for key, _ in selector.select(timeout=.5):
                    line = key.fileobj.readline()
                    if not line:
                        raise RuntimeError(key.data + ' stream closed')
                    if key.data == 'kernel':
                        logs['kernel.jsonl'].write(line); logs['kernel.jsonl'].flush()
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
                    sample['disk_stats'] = {dev: (Path('/sys/class/block') / dev / 'stat').read_text().strip()
                                            for dev in ['nvme0n1', 'nvme1n1']}
                    sample['phase'] = 'campaign' if (OUT / 'controller/campaign_location.json').exists() else 'startup' if process else 'baseline'
                    sample['voltage_warnings'] = hardware.warnings(sample)
                    logs['samples.jsonl'].write(json.dumps(sample) + '\n'); logs['samples.jsonl'].flush()
                    samples.append(sample); last_sensor = time.time()
                    reason = hardware.guard(sample)
                    if reason:
                        break
                if reason:
                    break
                if time.time() - last_sensor > 3:
                    raise RuntimeError('Sensor stale for three seconds')
                if process is None and time.time() - origin > 12 and len(samples) >= 5:
                    process = subprocess.Popen(command, env=env, stdout=logs['workload.log'], stderr=subprocess.STDOUT,
                                               pass_fds=fds, start_new_session=True)
                    print(json.dumps(dict(event='original_workload_started', unix=time.time(), pid=process.pid)), flush=True)
                if process is not None and process.poll() is not None:
                    reason = None if process.returncode == 0 else 'workload exit: ' + str(process.returncode)
                    break
            else:
                reason = 'independent1500second deadline'
        except BaseException as exc:
            reason = type(exc).__name__ + ': ' + str(exc)
        finally:
            # Mount provenance identifies only this replay's unique containers.
            for ident in owned_containers():
                subprocess.run(['docker', 'kill', ident], capture_output=True, timeout=10)
            if process is not None and process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
            for ident in owned_containers():
                subprocess.run(['docker', 'rm', '-f', ident], capture_output=True, timeout=10)
            subprocess.run(['docker', 'kill', monitor_name], capture_output=True, timeout=10)
            for child in children:
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=10)
            selector.close()
    result = dict(stop=reason, workload_exit_code=process.returncode if process else None,
                  samples=len(samples), min_v3v3=min((s['v3v3'] for s in samples), default=None),
                  min_v5=min((s['v5'] for s in samples), default=None),
                  all_nvme_live=all(s['nvme_states'] == ['live', 'live'] for s in samples), end_unix=time.time())
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    run()
