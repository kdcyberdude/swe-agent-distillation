from pathlib import Path
import json
from types import SimpleNamespace
import threading
import pytest

from benchmarks.training_perf import inference_adk_qat_fork_run as driver


def test_fork_client_receives_the_canonical_task_and_absolute_shared_deadline(monkeypatch):
    monkeypatch.setattr(driver.time, 'monotonic', lambda: 1000.)
    task = dict(instance_id='fastapi_5077', number=21, episode_key='fastapi_5077--r2-lane3')
    command = driver.episode_command(Path('/prepared/fork_worker.py'), Path('/run'), task, 6.5)
    assert command[1:3] == ['/prepared/fork_worker.py', 'task']
    assert command[command.index('--instance') + 1] == 'fastapi_5077'
    assert command[command.index('--episode-key') + 1] == task['episode_key']
    assert float(command[command.index('--deadline') + 1]) == 1006.5


@pytest.mark.parametrize('free_GiB', [15,16])
def test_memory_stalls_are_recorded_and_only_disk_exhaustion_stops_the_owned_parent(tmp_path, monkeypatch, free_GiB):
    group = tmp_path / 'groups/owned'
    group.mkdir(parents=True)
    cgroup = tmp_path / 'cgroup'
    cgroup.write_text('0::/owned\n')
    for name, content in dict(**{'cpu.stat':'usage_usec 1\n', 'cpu.max':'2400000 100000\n'},
            **{'cpuset.cpus.effective': '0-23\n', 'memory.current': '123', 'memory.peak': '456', 'memory.stat': 'anon 123\n',
               'memory.max': '171798691840\n', 'memory.events': 'max 9\noom 0\noom_kill 0\n',
               'memory.pressure': 'some avg10=1.00 avg60=0.10 avg300=0.02 total=1200\n',
               'io.pressure': 'some avg10=2.00 avg60=0.20 avg300=0.04 total=2400\n'}).items():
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
    monkeypatch.setattr(driver.shutil, 'disk_usage', lambda _: SimpleNamespace(free=free_GiB * 2**30))
    requests = []
    monkeypatch.setattr(driver.subprocess, 'run', lambda command, **kwargs: requests.append((command, kwargs)))
    limited = threading.Event()
    stop=threading.Event()
    monkeypatch.setattr(stop,'wait',lambda seconds:stop.set())
    driver.host_resources('owned-container', directory, stop, limited)
    assert limited.is_set() == (free_GiB<16)
    assert requests == ([(['docker', 'exec', 'owned-container', 'kill', '-TERM', '321'],
                         dict(check=True, timeout=5))] if free_GiB<16 else [])
    row=json.loads((directory/'performance/host_resources.jsonl').read_text())
    assert row['memory_max']=='171798691840'
    assert row['memory_events']=='max 9\noom 0\noom_kill 0\n'
    assert row['memory_pressure'].endswith('total=1200\n') and row['io_pressure'].endswith('total=2400\n')
    if free_GiB<16:
        row = json.loads((directory / 'resource_stop.json').read_text())
        assert row['free_disk_bytes'] == 15 * 2**30 and row['reason'].startswith('Scratch disk')


@pytest.mark.parametrize('observe',[False,True])
def test_CPU_isolation_pins_owned_server_before_actor_launch_and_restores_host(tmp_path,monkeypatch,observe):
    directory=tmp_path/'run';directory.mkdir();topology=tmp_path/'topology'
    for cpu in range(24):
        folder=topology/f'cpu{cpu}/topology';folder.mkdir(parents=True)
        (folder/'physical_package_id').write_text('0');(folder/'core_id').write_text(str(cpu))
    config=dict(model=driver.qat.MODEL,isolate_actor_cpus=True,observe_serving_cpu=observe,selected_batches=[128]*6,minutes=6)
    (directory/'config.json').write_text(json.dumps(config));mask=set(range(24));events=[]
    monkeypatch.setattr(driver.os,'sched_getaffinity',lambda _:set(mask))
    def affinity(pid,cpus):mask.clear();mask.update(cpus)
    monkeypatch.setattr(driver.os,'sched_setaffinity',affinity)
    def path(value):return topology if str(value)=='/sys/devices/system/cpu' else Path(value)
    monkeypatch.setattr(driver,'Path',path)
    monkeypatch.setattr(driver.shutil,'disk_usage',lambda _:SimpleNamespace(free=128*2**30))
    def isolation(command,**kwargs):
        if command[:2]==['docker','top']:
            assert command==['docker','top','owned','-eo','pid,comm']
            return 'PID COMMAND\n1234 python3\n5678 VLLMWorker\n'
        if command[:2]==['docker','inspect']:return '1234'
        assert command[:6]==['docker','exec','owned','/opt/adk/bin/python','/reproduction/fork_worker.py','isolate-serving']
        assert command[6:]==['--cpus',*map(str,range(12))]
        events.append('server_isolated')
        return json.dumps(dict(server_CPUs=list(range(12)),threads=[dict(pid=1,tid=1,after=list(range(12)))]))
    monkeypatch.setattr(driver.subprocess,'check_output',isolation)
    monkeypatch.setattr(driver,'process_counters',lambda pid:dict(start_ticks=pid))
    class Process:
        def __init__(self,command,**kwargs):
            assert events==['server_isolated'];events.append('actor_parent_started')
            (directory/'fork_ready.json').write_text(json.dumps(dict(pid=321,threads=1,cuda_initialized=False)))
        def poll(self):return None
        def wait(self,**kwargs):return 0
    monkeypatch.setattr(driver.subprocess,'Popen',Process)
    monkeypatch.setattr(driver,'stop_parent',lambda *a:events.append('parent_stopped'))
    monkeypatch.setattr(driver,'host_resources',lambda *a:None)
    c=config;name='owned'
    def worker(task,seconds):return dict(directory=directory,c=c,name=name)
    sentinel=lambda *a:None
    monkeypatch.setitem(worker.__globals__,'episode_command',sentinel)
    def campaign(*args):
        assert mask==set(range(12,24)) and config['actor_cpus']==list(range(12,24))
        assert json.loads((directory/'config.json').read_text())['actor_cpus']==list(range(12,24))
        assert args[4]({},1)['c'] is config
        events.append('campaign');return 'completed'
    assert driver.with_fork_parent(campaign,None,[],config,directory,worker,[])=='completed'
    report=json.loads((directory/'server_cpu_affinity.json').read_text())
    assert report['host_CPUs_before']==list(range(24)) and report['host_CPUs_during']==list(range(12,24))
    assert mask==set(range(24)) and worker.__globals__['episode_command'] is sentinel
    assert events==['server_isolated','actor_parent_started','campaign','parent_stopped']
    if observe:
        original=json.loads((directory/'server_processes.json').read_text())
        assert original['container_init_host_PID']==1234
        assert [r['pid'] for r in original['processes']]==[1234,5678]


@pytest.mark.parametrize('group,start,valid', [('/owned',23,True),('/other',23,False),('/owned',24,False)])
def test_serving_CPU_counters_parse_parenthesized_names_and_reject_foreign_or_reused_PIDs(tmp_path,monkeypatch,group,start,valid):
    proc=tmp_path/'proc/987';proc.mkdir(parents=True)
    fields=['0']*22;fields[0]='S'
    for index,value in [(7,11),(9,13),(11,17),(12,19),(19,start),(21,29)]:fields[index]=str(value)
    (proc/'stat').write_text('987 (worker (nested) name) '+' '.join(fields))
    (proc/'cgroup').write_text('0::'+group+'\n')
    def path(value):return tmp_path/str(value).lstrip('/')
    monkeypatch.setattr(driver,'Path',path)
    monkeypatch.setattr(driver.os,'sched_getaffinity',lambda pid:{2,3})
    row=driver.serving_counters([dict(pid=987,comm='worker',start_ticks=23)],'/owned')[0]
    if valid:
        assert row['user_ticks']==17 and row['system_ticks']==19
        assert row['minor_faults']==11 and row['major_faults']==13 and row['start_ticks']==23
        assert row['rss_bytes']==29*driver.os.sysconf('SC_PAGE_SIZE') and row['main_CPUs']==[2,3]
    else:assert row['error']==('outside_owned_cgroup' if group!='/owned' else 'PID_reused')
