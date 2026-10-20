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
import json,os,subprocess,sys,time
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
    tool=json.loads(subprocess.check_output([sys.executable,'-c',
        'import json,os;print(json.dumps(sorted(os.sched_getaffinity(0))))'])) if sys.argv[3]=='cpu_split' else None
    (episode/'result.json').write_text(json.dumps(dict(instance=instance,key=key,counter=counter,
        nice=os.getpriority(os.PRIO_PROCESS,0),CPUs=sorted(os.sched_getaffinity(0)),tool_CPUs=tool)))
original=sorted(os.sched_getaffinity(0))
serve(root,evaluate,2,30,actor_nice=5 if sys.argv[3]=='nice5' else 0,
    actor_cpus=[original[-1]] if sys.argv[3]=='cpu_split' else None)
(root/'parent_after_serve.json').write_text(json.dumps(dict(before=original,after=sorted(os.sched_getaffinity(0)))))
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


@pytest.mark.parametrize('service',['nice5'],indirect=True)
def test_only_fresh_actor_children_lower_CPU_priority_without_changing_affinity(service):
    import os
    directory,process=service
    parent_nice=os.getpriority(os.PRIO_PROCESS,process.pid)
    affinity=sorted(os.sched_getaffinity(process.pid))
    for number in range(2):
        key=f'canonical--priority{number}';episode=directory/'episodes'/key;episode.mkdir(parents=True)
        assert rpc(directory,dict(instance_id='canonical',episode_key=key,deadline=time.monotonic()+3),5)['exit_code']==0
        row=json.loads((episode/'result.json').read_text())
        assert row['nice']==parent_nice+5 and row['CPUs']==affinity and row['counter']==1
        recorded=json.loads((episode/'actor_stderr.log').read_text().splitlines()[0])
        assert recorded['type']=='actor_scheduler' and recorded['nice']==row['nice'] and recorded['CPUs']==affinity
        assert os.getpriority(os.PRIO_PROCESS,process.pid)==parent_nice


@pytest.mark.parametrize('priority',[-1,20,True])
def test_invalid_actor_priorities_are_rejected_before_starting_the_service(tmp_path,priority):
    from fork_worker import serve
    with pytest.raises(ValueError,match='niceness'):
        serve(tmp_path,lambda *args:None,1,1,actor_nice=priority)
    assert not (tmp_path/'fork_ready.json').exists()


@pytest.mark.parametrize('service',['cpu_split'],indirect=True)
def test_actor_and_tool_children_inherit_only_the_declared_CPUs(service):
    import os
    directory,process=service;caller=sorted(os.sched_getaffinity(0))
    ready=json.loads((directory/'fork_ready.json').read_text());expected=[caller[-1]]
    assert ready['parent_CPUs']==sorted(os.sched_getaffinity(process.pid))==expected
    for index in range(2):
        key=f'canonical--cpu{index}';episode=directory/'episodes'/key;episode.mkdir(parents=True)
        assert rpc(directory,dict(instance_id='canonical',episode_key=key,deadline=time.monotonic()+3),5)['exit_code']==0
        row=json.loads((episode/'result.json').read_text())
        assert row['CPUs']==row['tool_CPUs']==expected
        assert row['counter']==1 and row['nice']==ready['parent_nice']
    rpc(directory,dict(stop=True),2);process.wait(timeout=12)
    restored=json.loads((directory/'parent_after_serve.json').read_text())
    assert restored['before']==restored['after']==caller and sorted(os.sched_getaffinity(0))==caller


def test_serving_affinity_is_applied_to_actual_owned_threads_without_changing_caller(tmp_path,monkeypatch):
    import os
    import fork_worker
    caller=os.sched_getaffinity(0)
    if len(caller)<2:pytest.skip('Requires two allowed CPUs to demonstrate isolation')
    script='''
import json,os,threading,time
for _ in range(2):threading.Thread(target=time.sleep,args=(60,),daemon=True).start()
print(json.dumps(dict(pid=os.getpid())),flush=True)
time.sleep(60)
'''
    child=subprocess.Popen([sys.executable,'-c',script],stdout=subprocess.PIPE,text=True)
    try:
        pid=json.loads(child.stdout.readline())['pid'];assert pid==child.pid
        proc=tmp_path/'proc';(proc/'1').mkdir(parents=True)
        (proc/'1/cmdline').write_bytes(b'python3\0/reproduction/runtime.py\0serve\0')
        (proc/str(pid)).mkdir();(proc/str(pid)/'task').symlink_to(Path(f'/proc/{pid}/task'))
        original_path=Path
        def path(value):
            if str(value)=='/proc':return proc
            if str(value)=='/proc/1/cmdline':return proc/'1/cmdline'
            return original_path(value)
        monkeypatch.setattr(fork_worker,'Path',path)
        target=[min(caller)];report=fork_worker.isolate_serving(target)
        assert report['live_threads_verified']==3 and len(report['threads'])==3
        assert {r['pid'] for r in report['threads']}=={pid}
        assert all(r['before']==sorted(caller) and r['after']==target for r in report['threads'])
        assert all(os.sched_getaffinity(int(p.name))==set(target) for p in Path(f'/proc/{pid}/task').iterdir())
        assert os.sched_getaffinity(0)==caller
    finally:
        child.terminate();child.wait(timeout=5)


def test_serving_affinity_refuses_a_host_namespace_before_mutating_any_thread(tmp_path,monkeypatch):
    import fork_worker
    path=tmp_path/'cmdline';path.write_bytes(b'/sbin/init\0')
    monkeypatch.setattr(fork_worker,'Path',lambda _:path)
    monkeypatch.setattr(fork_worker.os,'sched_setaffinity',lambda *args:pytest.fail('Changed host affinity'))
    with pytest.raises(RuntimeError,match='PID namespace'):fork_worker.isolate_serving([0])


@pytest.mark.parametrize('cpus',[[],[True],[-1]])
def test_invalid_actor_affinity_is_rejected_before_startup(tmp_path,cpus):
    from fork_worker import serve
    with pytest.raises(ValueError,match='Actor CPUs'):serve(tmp_path,lambda *a:None,1,1,actor_cpus=cpus)
