from pathlib import Path
import json
from types import SimpleNamespace
import threading

from benchmarks.training_perf import inference_adk_qat_fork_run as driver


def test_fork_client_receives_the_canonical_task_and_absolute_shared_deadline(monkeypatch):
    monkeypatch.setattr(driver.time, 'monotonic', lambda: 1000.)
    task = dict(instance_id='fastapi_5077', number=21, episode_key='fastapi_5077--r2-lane3')
    command = driver.episode_command(Path('/prepared/fork_worker.py'), Path('/run'), task, 6.5)
    assert command[1:3] == ['/prepared/fork_worker.py', 'task']
    assert command[command.index('--instance') + 1] == 'fastapi_5077'
    assert command[command.index('--episode-key') + 1] == task['episode_key']
    assert float(command[command.index('--deadline') + 1]) == 1006.5


def test_disk_guard_stops_only_the_owned_fork_parent_before_scratch_exhaustion(tmp_path, monkeypatch):
    group = tmp_path / 'groups/owned'
    group.mkdir(parents=True)
    cgroup = tmp_path / 'cgroup'
    cgroup.write_text('0::/owned\n')
    for name, content in dict(**{'cpu.stat':'usage_usec 1\n', 'cpu.max':'2400000 100000\n'},
            **{'cpuset.cpus.effective': '0-23\n', 'memory.current': '123', 'memory.peak': '456', 'memory.stat': 'anon 123\n'}).items():
        (group / name).write_text(content)
    directory = tmp_path / 'run'
    (directory / 'performance').mkdir(parents=True)
    (directory / 'fork_ready.json').write_text('{"pid":321}')
    def path(value):
        if str(value) == '/proc/999/cgroup': return cgroup
        if str(value) == '/sys/fs/cgroup': return tmp_path / 'groups'
        return Path(value)
    monkeypatch.setattr(driver, 'Path', path)
    monkeypatch.setattr(driver.subprocess, 'check_output', lambda command, **kwargs: '999')
    monkeypatch.setattr(driver.shutil, 'disk_usage', lambda _: SimpleNamespace(free=15 * 2**30))
    requests = []
    monkeypatch.setattr(driver.subprocess, 'run', lambda command, **kwargs: requests.append((command, kwargs)))
    limited = threading.Event()
    driver.host_resources('owned-container', directory, threading.Event(), limited)
    assert limited.is_set() and requests == [(['docker', 'exec', 'owned-container', 'kill', '-TERM', '321'],
                                            dict(check=True, timeout=5))]
    row = json.loads((directory / 'resource_stop.json').read_text())
    assert row['free_disk_bytes'] == 15 * 2**30 and row['reason'].startswith('Scratch disk')
