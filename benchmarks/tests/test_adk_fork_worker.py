from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'official_adk'))
from fork_worker import request as rpc


@pytest.fixture
def service(tmp_path, request):
    # The service forks from its own single-threaded process, never from pytest.
    directory = tmp_path / ('long-parent-' * 8)
    directory.mkdir()
    script = '''
import json,os,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from fork_worker import serve
root=Path(sys.argv[2])
if sys.argv[3]=='delayed':
    original_fork=os.fork
    def fork():
        pid=original_fork()
        if pid==0:time.sleep(.2)
        return pid
    os.fork=fork
counter=0
def evaluate(instance,key):
    global counter
    counter+=1
    episode=root/'episodes'/key
    (episode/'started.json').write_text(json.dumps(dict(instance=instance,counter=counter)))
    if instance=='slow':time.sleep(60)
    (episode/'result.json').write_text(json.dumps(dict(instance=instance,key=key,counter=counter)))
serve(root,evaluate,2,30)
'''
    process = subprocess.Popen([sys.executable, '-c', script, str(Path(__file__).resolve().parents[1] / 'official_adk'),
                                str(directory), getattr(request, 'param', 'normal')],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 5
    while not (directory / 'fork_ready.json').exists():
        assert process.poll() is None and time.monotonic() < deadline
        time.sleep(.01)
    try:
        yield directory, process
    finally:
        if process.poll() is None:
            rpc(directory, dict(stop=True), 2)
            process.wait(timeout=12)
        assert process.returncode == 0


def test_fresh_children_keep_canonical_inputs_and_do_not_share_mutated_globals(service):
    directory, _ = service
    def execute(index):
        key = f'canonical--lane{index}'
        (directory / 'episodes' / key).mkdir(parents=True)
        assert rpc(directory, dict(instance_id='canonical', episode_key=key,
                                      deadline=time.monotonic() + 3), 5)['exit_code'] == 0
        return json.loads((directory / 'episodes' / key / 'result.json').read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(execute, range(2)))
    assert [r['counter'] for r in rows] == [1, 1]
    assert all(r['instance'] == 'canonical' for r in rows)
    assert len({r['key'] for r in rows}) == 2


def test_expired_tasks_never_start_and_interruptions_retain_partial_evidence(service):
    directory, process = service
    key = 'slow--lane0'
    episode = directory / 'episodes' / key
    episode.mkdir(parents=True)
    assert rpc(directory, dict(instance_id='slow', episode_key=key,
                                  deadline=time.monotonic() - 1), 2)['exit_code'] == 124
    assert not (episode / 'started.json').exists()
    assert rpc(directory, dict(instance_id='slow', episode_key=key,
                                  deadline=time.monotonic() + .1), 3)['exit_code'] == 124
    assert (episode / 'started.json').exists()
    assert not (episode / 'result.json').exists()
    assert process.poll() is None


@pytest.mark.parametrize('service', ['delayed'], indirect=True)
def test_a_child_delayed_past_its_absolute_deadline_does_not_begin_evaluation(service):
    directory, _ = service
    episode = directory / 'episodes' / 'canonical--delayed'
    episode.mkdir(parents=True)
    result = rpc(directory, dict(instance_id='canonical', episode_key=episode.name,
                                    deadline=time.monotonic() + .05), 3)
    assert result['exit_code'] == 124
    assert not (episode / 'started.json').exists()
