"""The host must outlive bounded worker cleanup and preserve its final partial evidence."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / 'official_adk'
sys.path.insert(0, str(HERE))
import fork_worker
from local_settings import DEFAULTS

spec = importlib.util.spec_from_file_location('deadline_benchmark', HERE / 'benchmark.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_rpc_connection_and_send_time_count_toward_one_total_reply_budget(tmp_path, monkeypatch):
    now = [100.]
    limits = []
    class Client:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def settimeout(self, value): limits.append(value)
        def connect(self, path): now[0] += .4
        def sendall(self, value): now[0] += .4
        def makefile(self, mode): return self
        def readline(self, limit): return b'{"exit_code":0}\n'
    monkeypatch.setattr(fork_worker.socket, 'socket', lambda *args: Client())
    monkeypatch.setattr(fork_worker.time, 'monotonic', lambda: now[0])
    assert fork_worker.request(tmp_path, dict(stop=True), 1)['exit_code'] == 0
    assert limits == pytest.approx([1., .6, .2])


@pytest.mark.parametrize('cleanup_code', [124, 1])
def test_host_waits_for_bounded_cleanup_and_retains_the_finished_partial(tmp_path, monkeypatch, cleanup_code):
    (tmp_path / 'server_config.json').write_text('{}')
    episode = tmp_path / 'episodes/fixture'
    retained, waits = [], []
    monkeypatch.setitem(sys.modules, 'retain_inference', SimpleNamespace(retain_episode=lambda p: retained.append(p)))
    monkeypatch.setattr(benchmark, 'episode_command', lambda *args: ['owned-worker'])
    class Worker:
        returncode = None
        pid = 123
        def __init__(self, *args, **kwargs):
            (episode / 'events.jsonl').write_text('partial original event\n')
        def wait(self, timeout=None):
            waits.append(timeout)
            if len(waits) == 1 or timeout < 16:
                raise subprocess.TimeoutExpired('owned-worker', timeout)
            (episode / 'result.json').write_text('{"status":"running","partial":true}')
            self.returncode = cleanup_code
            return cleanup_code
        def poll(self): return self.returncode
    monkeypatch.setattr(benchmark.subprocess, 'Popen', Worker)
    monkeypatch.setattr(benchmark, 'stop_process', lambda p: None)
    def run():
        return benchmark.run_episode(DEFAULTS | dict(repository_root=str(tmp_path)),
            dict(number=1, instance_id='fixture'), tmp_path, 'owned', .1)
    if cleanup_code == 1:
        with pytest.raises(RuntimeError, match='cleanup failed with exit code1'):
            run()
        import json
        record = json.loads((episode / 'result.json').read_text())
    else:
        record = run()
    assert record['status'] == 'interrupted' and record['partial']
    assert not record['stopped_by_user'] and retained == [episode]
    assert (episode / 'events.jsonl').read_text() == 'partial original event\n'
    assert waits[0] == .1 and waits[1] > 16
