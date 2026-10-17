"""QAT ADK campaign using one CPU-only preload parent and isolated task forks."""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import inference_adk_qat_run as qat


def episode_command(helper, directory, task, seconds):
    return [sys.executable, str(helper), 'task', '--directory', str(directory),
        '--instance', task['instance_id'], '--episode-key', task.get('episode_key') or task['instance_id'],
        '--deadline', str(time.monotonic() + seconds)]


def host_resources(name, directory, stop):
    pid = subprocess.check_output(['docker', 'inspect', '-f', '{{.State.Pid}}', name], text=True).strip()
    relative = Path(f'/proc/{pid}/cgroup').read_text().strip().split('::', 1)[1]
    group = Path('/sys/fs/cgroup') / relative.lstrip('/')
    while not stop.is_set():
        metrics = directory / 'performance'
        if metrics.exists():
            row = dict(monotonic_ns=time.monotonic_ns(),
                cpu_stat=(group / 'cpu.stat').read_text(), cpu_max=(group / 'cpu.max').read_text(),
                cpuset=(group / 'cpuset.cpus.effective').read_text(),
                memory_current=int((group / 'memory.current').read_text()),
                memory_peak=int((group / 'memory.peak').read_text()),
                memory_stat=(group / 'memory.stat').read_text())
            with (metrics / 'host_resources.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
        stop.wait(2)


def with_fork_parent(original, campaign, selected, config, directory, worker, uuids):
    # The pinned benchmark supplies this closure; retain its normal deadline,
    # result accounting, per-episode isolation and evidence retention.
    closure = inspect.getclosurevars(worker).nonlocals
    if closure['directory'] != directory or closure['c']['model'] != qat.MODEL:
        raise ValueError('Unexpected official ADK worker closure')
    name = closure['name']
    prepared = Path(worker.__globals__['__file__']).parent
    helper = prepared / 'fork_worker.py'
    spec = importlib.util.spec_from_file_location('qat_fork_protocol', helper)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    old_command = worker.__globals__['episode_command']
    worker.__globals__['episode_command'] = lambda task, name, seconds: episode_command(helper, directory, task, seconds)
    command = ['docker', 'exec', name, '/opt/adk/bin/python', '/reproduction/fork_worker.py', 'serve',
        '--capacity', str(sum(config['selected_batches'])), '--seconds', str(config['minutes'] * 60 + 120)]
    stop = threading.Event()
    thread = None
    with (directory / 'fork_server.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 45
            while not (directory / 'fork_ready.json').exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('CPU-only ADK preload parent did not become ready')
                time.sleep(.05)
            ready = json.loads((directory / 'fork_ready.json').read_text())
            if ready['threads'] != 1 or ready['cuda_initialized']:
                raise RuntimeError('Unsafe ADK preload parent')
            thread = threading.Thread(target=host_resources, args=(name, directory, stop), daemon=True)
            thread.start()
            return original(campaign, selected, config, directory, worker, uuids)
        finally:
            stop.set()
            if thread:
                thread.join(timeout=5)
            worker.__globals__['episode_command'] = old_command
            if (directory / 'fork.sock').exists():
                protocol.request(directory, dict(stop=True), 2)
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()  # The owning benchmark also removes its container.
                process.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original = qat.observe_campaign
    qat.observe_campaign = lambda *a: with_fork_parent(original, *a)
    try:
        qat.run(args)
    finally:
        location = args.output / 'campaign_location.json'
        if location.exists():
            directory = Path(json.loads(location.read_text())['directory'])
            records = Path(json.loads(args.spec.read_text())['records']) / directory.name
            records.mkdir(parents=True, exist_ok=True)
            for name in ('fork_server.log', 'fork_ready.json'):
                if (directory / name).exists():
                    shutil.copyfile(directory / name, records / name)
