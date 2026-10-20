"""Read owned outside-container memory once during warmup; change no worker."""
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'


def stat(pid):
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return int(fields[19])


def measurement_started(run, margin=0):
    path=run/'performance/window.json'
    return path.exists() and time.monotonic()+margin>=json.loads(path.read_text())['start_monotonic']


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(30)
    manifest=json.loads((PREP/'job.json').read_text())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    assert not (job/'receipt.json').exists()
    launch=json.loads((job/'launch.json').read_text());pid=launch['pid'];identity=stat(pid)
    command=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert b'inference_adk_qat_mtp2_fd_adk.py' in command and b'RAM201_fd_v649' in command
    location=json.loads((job/'worker/campaign_location.json').read_text())
    run=Path(location['directory']);assert 'RAM201_fd_v649' in str(run)
    assert not measurement_started(run,30),'Require at least30seconds before declared measurement'
    before=time.monotonic_ns();pending=[pid];seen=set();rows=[];errors=[]
    while pending:
        child=pending.pop()
        if child in seen:continue
        seen.add(child)
        try:
            start=stat(child)
            for thread in Path(f'/proc/{child}/task').iterdir():
                pending.extend(map(int,(thread/'children').read_text().split()))
            argv=Path(f'/proc/{child}/cmdline').read_bytes()
            counters={line.split(':',1)[0]:int(line.split()[1])*1024
                for line in Path(f'/proc/{child}/smaps_rollup').read_text().splitlines()[1:]
                if len(line.split())==3 and line.split()[2]=='kB'}
            assert stat(child)==start
            rows.append(dict(pid=child,start_ticks=start,actor_RPC_client=b'fork_worker.py' in argv and b'\0task\0' in argv,
                PSS_bytes=counters['Pss'],private_dirty_bytes=counters['Private_Dirty']))
        except (OSError,ValueError,AssertionError) as error:errors.append(dict(pid=child,error=str(error)))
    assert stat(pid)==identity and not (job/'receipt.json').exists()
    server=json.loads((run/'server_processes.json').read_text());container=server['container_init_host_PID']
    assert b'/reproduction/runtime.py' in Path(f'/proc/{container}/cmdline').read_bytes()
    relative=Path(f'/proc/{container}/cgroup').read_text().strip().split('::',1)[1]
    group=Path('/sys/fs/cgroup')/relative.lstrip('/')
    inside=int((group/'memory.current').read_text());limit=int((group/'memory.max').read_text())
    assert limit==201*2**30
    after=time.monotonic_ns();outside=sum(row['PSS_bytes'] for row in rows)
    report=dict(owned_root_PID=pid,root_start_ticks=identity,before_monotonic_ns=before,after_monotonic_ns=after,
        observed_processes=len(rows),actor_RPC_clients=sum(row['actor_RPC_client'] for row in rows),
        outside_container_PSS_GiB=outside/2**30,container_current_GiB=inside/2**30,
        container_limit_GiB=limit/2**30,observed_sum_GiB=(outside+inside)/2**30,
        queue_reservation_GiB=manifest['max_ram_gib'],processes=rows,read_errors=errors,
        measurement_started_during_sample=measurement_started(run),
        scope='One read-only warmup snapshot of the verified owned worker and descendants. '
              'Docker process membership remains in the separately read owned cgroup; host '
              'RPC clients remain outside it. A sampled PSS plus cgroup-current sum is not '
              'a peak, an atomic total, all charged global page cache or a new enforced limit. '
              'No worker priority/affinity, memory cap, sources, ports or GPU state changes.')
    with (PREP/'outside_container_memory_sample_v656.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('observed_processes','actor_RPC_clients',
        'outside_container_PSS_GiB','container_current_GiB','observed_sum_GiB','measurement_started_during_sample')}))
