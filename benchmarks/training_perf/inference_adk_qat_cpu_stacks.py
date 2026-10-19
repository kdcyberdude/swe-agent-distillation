"""Take two bounded Python CPU profiles of an owned ADK run during warmup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counters(pid):
    root=Path('/proc')/str(pid)
    raw=(root/'stat').read_text();tail=raw.rsplit(')',1)[1].split()
    namespace=next(line for line in (root/'status').read_text().splitlines() if line.startswith('NSpid:'))
    return dict(pid=pid,comm=raw.split('(',1)[1].rsplit(')',1)[0],
        start_ticks=int(tail[19]),CPU_ticks=int(tail[11])+int(tail[12]),
        namespace_PID=int(namespace.split()[-1]),cgroup=(root/'cgroup').read_text().strip().split('::',1)[1])


def snapshot(group):
    result={}
    for value in (Path('/sys/fs/cgroup')/group.lstrip('/')/'cgroup.procs').read_text().split():
        try:
            row=counters(int(value))
            if row['cgroup']==group:result[row['pid']]=row
        except (OSError,ValueError,StopIteration):pass
    return result


def select_targets(before,after,serving):
    rows=[]
    for pid,row in after.items():
        old=before.get(pid)
        if old and old['start_ticks']==row['start_ticks'] and row['CPU_ticks']>=old['CPU_ticks']:
            rows.append(row|dict(delta_CPU_ticks=row['CPU_ticks']-old['CPU_ticks']))
    rows.sort(key=lambda r:r['delta_CPU_ticks'],reverse=True)
    engine=next((r for r in rows if r['pid'] in serving and 'Engine' in r['comm']),None)
    actor=next((r for r in rows if r['pid'] not in serving and
        r['comm'].lower().startswith(('python','pytest')) and r['delta_CPU_ticks']>0),None)
    return rows,[(label,row) for label,row in (('engine',engine),('other_python',actor)) if row]


def command(binary,output,container,pid,cpus,label):
    if not re.fullmatch('[0-9a-f]{64}',container) or type(pid) is not int or pid<1:
        raise ValueError('Require an owned private container and explicit namespace PID')
    return ['docker','run','--rm','--pull=never','--runtime=runc','--network=none','--read-only',
        '--cap-drop=ALL','--cap-add=SYS_PTRACE','--pid=container:'+container,'--user=0:0',
        '--group-add='+str(Path(output).stat().st_gid),
        '--cpus=1','--memory=512m','--memory-swap=512m','--pids-limit=32',
        '--cpuset-cpus='+','.join(map(str,cpus)),'--tmpfs','/tmp:rw,size=16m',
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
        '--mount',f'type=bind,src={binary},dst=/profiler,readonly',
        '--mount',f'type=bind,src={output},dst=/profiles',
        '--entrypoint=/profiler',IMAGE,'record','--pid',str(pid),'--duration','5',
        '--rate','49','--threads','--nonblocking','--format','speedscope',
        '--output','/profiles/'+label+'.json']


def run(job,plan,output):
    output.mkdir(parents=True,mode=0o770,exist_ok=False)
    output.chmod(0o770)
    manifest=read(plan);binary=Path(manifest['binary'])
    assert sha(binary)==manifest['binary_sha256']
    recipe=read(job/'job.json')
    assert recipe['label']==manifest['expected_job_label']
    assert recipe['source_sha256'][str(Path(__file__).resolve())]==sha(Path(__file__))
    launch=read(job/'launch.json');owner=launch['pid']
    assert launch['gpus']==list(range(6)) and len(launch['cores'])==26
    assert manifest['expected_spec'].encode() in Path(f'/proc/{owner}/cmdline').read_bytes()
    cpus=launch['cores'][-2:];os.sched_setaffinity(0,cpus)
    deadline=time.monotonic()+900
    while time.monotonic()<deadline:
        os.kill(owner,0)
        location=job/'worker/campaign_location.json'
        if location.exists():
            directory=Path(read(location)['directory']);window=directory/'performance/window.json'
            try:
                if 'campaign_start_monotonic' in read(window):break
            except (OSError,json.JSONDecodeError):pass
        time.sleep(5)
    else:raise TimeoutError('Owned campaign did not establish a clock')
    clocks=read(window);target=clocks['campaign_start_monotonic']+300
    while time.monotonic()<target:
        os.kill(owner,0);time.sleep(max(0,min(5,target-time.monotonic())))
    if time.monotonic()+25>=clocks['start_monotonic']:
        raise ValueError('CPU profiling must finish before measurement')
    original=read(directory/'server_processes.json')
    init=counters(original['container_init_host_PID']);group=init['cgroup']
    match=re.fullmatch(r'(?:docker-)?([0-9a-f]{64})(?:\.scope)?',group.rsplit('/',1)[-1])
    if not match:raise ValueError('Owned Docker cgroup identity missing')
    container=match[1]
    info=json.loads(subprocess.check_output(['docker','inspect',container],text=True,timeout=10))[0]
    assert info['State']['Running'] and info['State']['Pid']==init['pid'] and info['Image']==IMAGE
    assert init['namespace_PID']==1
    before=snapshot(group);sample_begin=time.monotonic_ns();time.sleep(2);after=snapshot(group)
    rows,targets=select_targets(before,after,{r['pid'] for r in original['processes']})
    (output/'selection.json').write_text(json.dumps(dict(container=container,init=init,
        rows=rows[:30],targets=targets,sample_begin_ns=sample_begin,sample_end_ns=time.monotonic_ns(),
        scope='Stable observed self-CPU counters only; short-lived processes can be missed. No arguments, environment or model data recorded.'),indent=2)+'\n')
    profiles=[]
    for label,row in targets:
        current=counters(row['pid'])
        if current['start_ticks']!=row['start_ticks'] or current['cgroup']!=group:
            raise ValueError('Selected process changed identity')
        assert sha(binary)==manifest['binary_sha256'] and time.monotonic()+12<clocks['start_monotonic']
        argv=command(binary,output,container,current['namespace_PID'],cpus,label)
        begin=time.monotonic_ns();result=subprocess.run(argv,capture_output=True,text=True,timeout=12)
        end=time.monotonic_ns()
        (output/(label+'_stdout.txt')).write_text(result.stdout)
        (output/(label+'_stderr.txt')).write_text(result.stderr)
        profiles.append(dict(label=label,host_PID=row['pid'],command=argv,exit_code=result.returncode,
            begin_monotonic_ns=begin,end_monotonic_ns=end))
        if end/1e9>=clocks['start_monotonic']:raise ValueError('Profile crossed measurement boundary')
    result=dict(completed=True,profiles=profiles,campaign_window=clocks,
        source_sha256=sha(Path(__file__)),binary_sha256=manifest['binary_sha256'],
        files={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.is_file()},
        scope='Two five-second49Hz nonblocking Python stack samples, owned private PID namespace only, '
            'warmup before measurement. No locals, GPU visibility, model/API/tool changes or peer profiling. '
            'Raw stacks stay on artifact disk, outside acting-model inputs. Native C internals are not attributed.')
    (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(completed=True,profiles=[dict(label=p['label'],exit_code=p['exit_code']) for p in profiles])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:run(args.job,args.plan,args.output)
    except Exception as error:
        if args.output.is_dir():
            with (args.output/'collector_failure.json').open('x') as stream:
                stream.write(json.dumps(dict(type=type(error).__name__,error=str(error),
                    monotonic_ns=time.monotonic_ns(),scope='Collector failure only; no inference restart or source change.'))+'\n')
        raise
