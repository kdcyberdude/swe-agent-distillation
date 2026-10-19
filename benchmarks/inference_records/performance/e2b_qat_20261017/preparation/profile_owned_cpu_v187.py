"""Sample only this queue-owned container during warmup, without stopping it."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parent/'owned_cpu_profile_v187'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-prefill-after-firmware-setup8-b128-w480-m120-20261018-v183'
BINARY=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/cpu_profile_tools_v185/bin/py-spy').resolve()
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/owned_cpu_profile_v187')
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def read(path):return json.loads(path.read_text())
def write(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def stat(pid,group):
    p=Path(f'/proc/{pid}')
    if (p/'cgroup').read_text().strip().split('::',1)[1]!=group:raise ValueError('Foreign cgroup')
    f=(p/'stat').read_text().rsplit(')',1)[1].split()
    status=(p/'status').read_text().splitlines()
    command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    category=('adk_fork_actor' if 'fork_worker.py' in command else 'pip_install' if 'pip' in command else 'pytest' if 'pytest' in command else 'other')
    return dict(pid=pid,category=category,comm=(p/'comm').read_text().strip(),start_ticks=int(f[19]),
        user_ticks=int(f[11]),system_ticks=int(f[12]),
        namespace_pid=int(next(s for s in status if s.startswith('NSpid:')).split()[-1]))


if __name__=='__main__':
    os.sched_setaffinity(0,{46});OUT.mkdir(exist_ok=False);RUNTIME.mkdir(exist_ok=False)
    location=read(JOB/'worker/campaign_location.json');run=Path(location['directory'])
    window=read(run/'performance/window.json')
    if time.monotonic()+90>=window['start_monotonic']:raise ValueError('Insufficient warmup headroom')
    original=read(run/'server_processes.json');pid=original['container_init_host_PID']
    group=Path(f'/proc/{pid}/cgroup').read_text().strip().split('::',1)[1]
    container=group.rsplit('docker-',1)[1].removesuffix('.scope')
    inspect=json.loads(subprocess.check_output(['docker','inspect',container],text=True,timeout=10))[0]
    if inspect['State']['Pid']!=pid:raise ValueError('Owned container identity changed')
    group_path=Path('/sys/fs/cgroup')/group.lstrip('/')
    write('plan.json',dict(job=str(JOB),owned_container=container,cgroup=group,source_sha256=sha(Path(__file__)),
        py_spy_version='0.4.2',py_spy_sha256=sha(BINARY),binary=str(BINARY),image=IMAGE,
        max_profiles=4,seconds_each=10,rate_Hz=50,CPU_limit=1,memory_MiB=256,profile_CPU=46,
        measured_window_start=window['start_monotonic'],
        reason='V182 uses23.3/24 CPU cores, with4.8 in serving processes, while sampled replica waiting queues are nearly empty. Aggregate counters cannot locate the actor/tool Python work.',
        scope='Warmup only; nonblocking sampling, no local variables, no engine arithmetic/source/affinity changes. Target PID namespace is the owned container, never host-wide; preserve all samples/failures. Warmup sampling does not establish unprofiled performance.'))
    def collect():
        result={}
        for value in (group_path/'cgroup.procs').read_text().split():
            try:result[int(value)]=stat(int(value),group)
            except (OSError,StopIteration):pass
        return result
    first=collect();begin=time.monotonic();time.sleep(5);last=collect();elapsed=time.monotonic()-begin
    rates=[]
    for pid,a in first.items():
        b=last.get(pid)
        if b and a['start_ticks']==b['start_ticks']:
            rates.append(dict(**b,cores=(b['user_ticks']+b['system_ticks']-a['user_ticks']-a['system_ticks'])/os.sysconf('SC_CLK_TCK')/elapsed))
    rates.sort(key=lambda r:r['cores'],reverse=True);write('owned_process_CPU.json',dict(seconds=elapsed,processes=rates))
    serving={r['pid'] for r in original['processes']}
    actors=[r for r in rates if r['pid'] not in serving and r['comm'].startswith('python') and r['category']=='adk_fork_actor'][:2]
    workers=[r for r in rates if r['comm'].startswith('VLLM::Worker')][:1]
    engines=[r for r in rates if r['comm'].startswith('VLLM::EngineCor')][:1]
    selected=actors+workers+engines;write('selected.json',selected)
    receipts=[]
    for index,row in enumerate(selected):
        if time.monotonic()+20>=window['start_monotonic']:raise ValueError('Refuse profiling near measurement')
        try:
            current=stat(row['pid'],group)
        except FileNotFoundError:
            receipts.append(dict(target=row,status='exited_before_attachment',exit_code=None))
            write('receipts.json',receipts);continue
        assert current['start_ticks']==row['start_ticks']
        name=f"{index}_{row['pid']}";output=RUNTIME/(name+'.json')
        output.touch(exist_ok=False);output.chmod(0o666)
        command=['docker','run','--rm','--pull=never','--network=none','--read-only','--cap-drop=ALL',
            '--cap-add=SYS_PTRACE','--user=0:0','--cpus=1','--cpuset-cpus=46','--memory=256m',
            '--pid=container:'+container,'--mount',f'type=bind,src={BINARY},dst=/py-spy,readonly',
            '--mount',f'type=bind,src={RUNTIME},dst=/profiles','--entrypoint=/py-spy',IMAGE,
            'record','--pid',str(row['namespace_pid']),'--duration','10','--rate','50','--nonblocking',
            '--format','speedscope','--output','/profiles/'+output.name]
        start=time.monotonic()
        with (OUT/(name+'.log')).open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=30)
        receipt=dict(target=row,command=command,exit_code=result.returncode,start_monotonic=start,end_monotonic=time.monotonic())
        if output.exists():
            target=OUT/output.name;target.write_bytes(output.read_bytes());receipt.update(bytes=target.stat().st_size,sha256=sha(target))
        receipts.append(receipt);write('receipts.json',receipts)
    write('completion.json',dict(completed=True,profiles=len(receipts),successes=sum(r['exit_code']==0 for r in receipts),
        all_ended_before_measurement=all(r.get('end_monotonic',0)<window['start_monotonic'] for r in receipts)))
    print(json.dumps(read(OUT/'completion.json')))
