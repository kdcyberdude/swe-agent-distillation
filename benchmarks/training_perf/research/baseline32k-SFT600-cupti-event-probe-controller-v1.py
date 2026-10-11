"""Default-off existing seven-FD queue-controlled all6 event-only clock probe."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
WORKER=HERE/'baseline32k-SFT600-cupti-event-probe-worker-v1.py'
spec=importlib.util.spec_from_file_location('all6_event_probe_worker',WORKER)
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}');return
    plan=worker.admission(worker.AP)
    worker.require(args.output is not None,'Actual queued output')
    output=args.output.resolve();output.mkdir(exist_ok=False)
    sys.path[:0]=[str(HERE),str(HERE.parent)]
    import pm_sft_pcie_controller_v1 as base
    descriptors=base.inherited_leases(base.LAB,plan['GPU_UUIDs'])
    worker.require(len(descriptors)==7 and len(os.sched_getaffinity(0))==8
        and os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==plan['GPU_UUIDs'],
        'Existing all6 inherited seven-FD queue and8CPU ingress')
    launch,job=worker.read(output.parent/'launch.json'),worker.read(output.parent/'job.json')
    worker.require(launch['pid']==os.getpid() and launch['command']==[
        str(worker.ROOT/'benchmarks/.venv/bin/python'),str(Path(__file__).resolve()),'--run','--output',str(output)]
        and launch['job_sha256']==worker.sha(output.parent/'job.json')
        and launch['source_sha256']==job['source_sha256']==worker.queue_sources(plan)
        and launch['uuids']==plan['GPU_UUIDs'] and launch['gpus']==job['gpus']==list(range(6)),
        'Actual source-pinned all6 root queued process')
    initial=base.sample(base.LAB)
    graphics={i:{o['pid'] for o in initial['gpus'][i]['owners'] if o['type']=='G'} for i in range(6)}
    for i in range(6):base.owner_gate(initial,i,graphics[i],set())
    began=time.monotonic();processes={};handles=[];parent=os.getpid()
    summary=dict(passed=False,scope='Observed event clock witnesses only',
        full600_clock_mapping_qualified=False,observer_overhead_qualified=False,owners_before=initial)
    def child(core):
        os.sched_setaffinity(0,{core})
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=parent:os._exit(1)
    def terminated(signum,frame):raise InterruptedError('Probe controller terminated: '+str(signum))
    signal.signal(signal.SIGTERM,terminated);signal.signal(signal.SIGINT,terminated)
    cores=sorted(os.sched_getaffinity(0));peak_rss=0;peak_memory={i:initial['gpus'][i]['memory_mib'] for i in range(6)}
    try:
        for rank in range(6):
            command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',
                str(worker.AP),'--output',str(output),'--rank',str(rank)]
            log=(output/f'rank{rank}.log').open('x');handles.append(log)
            process=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['GPU_UUIDs'][rank]),
                stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(descriptors.values()),
                start_new_session=True,preexec_fn=lambda rank=rank:child(cores[rank]))
            processes[rank]=process
            base.write(output/f'rank{rank}.launch.json',dict(pid=process.pid,controller_pid=parent,
                command=command,plan_sha256=worker.sha(worker.AP)))
        os.sched_setaffinity(0,set(cores[6:]))
        while True:
            worker.require(time.monotonic()-began<40,'Fixed40second controller budget')
            snapshot=base.sample(base.LAB)
            native_pids={p.pid for p in processes.values()}
            for rank in range(6):
                base.owner_gate(snapshot,rank,graphics[rank],native_pids)
                peak_memory[rank]=max(peak_memory[rank],snapshot['gpus'][rank]['memory_mib'])
                worker.require(peak_memory[rank]-initial['gpus'][rank]['memory_mib']<=256,
                    'Incremental256MiB/card event-only budget')
            rss=0
            for pid in [parent,*[p.pid for p in processes.values()]]:
                status=Path('/proc')/str(pid)/'status'
                if status.exists():rss+=next((int(s.split()[1])*1024 for s in status.read_text().splitlines()
                    if s.startswith('VmRSS:')),0)
            peak_rss=max(peak_rss,rss);worker.require(rss<=8*2**30,'8GiB aggregate probe RSS')
            if all(p.poll() is not None for p in processes.values()):break
            worker.require(all(p.poll() in (None,0) for p in processes.values()),'Native clock witness rejected/unknown')
            time.sleep(.1)
        rows=[]
        for rank,process in processes.items():
            worker.require(process.returncode==0,'Actual per-GPU event clock witness failed/unknown')
            rows.append(worker.validate_result(worker.read(output/f'rank{rank}.events.json'),rank,plan['GPU_UUIDs'][rank]))
        summary.update(passed=True,all6_observed_event_witnesses_passed=True,event_records=192,
            same_source_all6=True,actual_SM_counts={'89':3,'120':3},kernel_trace=False,
            clock_qualification='Only retained192 event-only probes; native loaded-work bounds and overhead remain unknown')
    except BaseException as error:
        summary.update(error=type(error).__name__+': '+str(error));raise
    finally:
        for process in processes.values():
            if process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
        for handle in handles:handle.close()
        summary.update(seconds=time.monotonic()-began,exit_codes={str(i):p.returncode for i,p in processes.items()},
            peak_aggregate_RSS_bytes=peak_rss,peak_incremental_GPU_MiB={str(i):peak_memory[i]-initial['gpus'][i]['memory_mib'] for i in range(6)})
        worker.write(output/'summary.json',summary)


if __name__=='__main__':main()
