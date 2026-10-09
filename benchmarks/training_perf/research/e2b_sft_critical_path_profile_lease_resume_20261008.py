"""Verify queue-owned locks on the exact live torchrun launch ancestor."""
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process(pid):
    fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid, state=fields[0], ppid=int(fields[1]), pgrp=int(fields[2]),
        session=int(fields[3]), start_ticks=int(fields[19]))


def ancestry():
    rows=[];pid=os.getpid()
    for _ in range(32):
        row=process(pid);rows.append(row)
        if pid==1:return rows
        require(row['ppid']>0 and row['ppid'] not in [r['pid'] for r in rows], 'Invalid live process ancestry')
        pid=row['ppid']
    raise ValueError('Bounded live launch ancestry exhausted')


def ancestor_lock_witness(launch, expected_command, wanted):
    """Read-only ownership proof except fresh nonblocking conflict probes."""
    require(launch['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'Queued launch boot changed')
    require(launch['command']==expected_command and type(launch['pid']) is int, 'Exact queued launch argv/PID required')
    chain=ancestry();matches=[r for r in chain if r['pid']==launch['pid']]
    require(len(matches)==1 and chain[0]['pid']!=launch['pid'], 'Exact launch must be a live rank ancestor')
    owner=matches[0];require(owner['state'] not in ('Z','X') and owner['pgrp']==owner['session']==owner['pid']
        and chain[0]['ppid']==owner['pid'] and chain[0]['pgrp']==chain[0]['session']==chain[0]['pid'],
        'Exact queue launch session/direct torchrun rank session ownership')
    executable=Path(expected_command[0]);shebang=executable.open().readline().strip()
    require(shebang.startswith('#!') and len(shebang[2:].split())==1, 'Exact torchrun interpreter shebang')
    cmdline=(Path('/proc')/str(owner['pid'])/'cmdline').read_bytes().split(b'\0')[:-1]
    argv=[part.decode() for part in cmdline]
    require(argv==[shebang[2:],*expected_command], 'Live torchrun argv differs from exact queued command')
    boot_seconds=int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    launched=datetime.fromisoformat(launch['started_utc']).timestamp()
    actual_start=boot_seconds+owner['start_ticks']/os.sysconf('SC_CLK_TCK')
    require(abs(launched-actual_start)<=5, 'Live launch PID start-time/recorded epoch mismatch')
    found={}
    for entry in (Path('/proc')/str(owner['pid'])/'fd').iterdir():
        try:
            path=os.readlink(entry)
            if path not in wanted:continue
            descriptor_stat=entry.stat();target_stat=Path(path).stat()
            require((descriptor_stat.st_dev,descriptor_stat.st_ino)==(target_stat.st_dev,target_stat.st_ino), 'Lease descriptor inode changed')
            lines=(entry.parent.parent/'fdinfo'/entry.name).read_text().splitlines()
            locks=[line for line in lines if line.startswith('lock:') and 'FLOCK' in line.split() and wanted[path] in line.split()]
            require(len(locks)==1 and path not in found, 'Unique inherited ancestor FLOCK required')
            found[path]=dict(fd=int(entry.name),mode=wanted[path],device=target_stat.st_dev,inode=target_stat.st_ino,lock=locks[0])
        except FileNotFoundError:
            continue
    require(set(found)==set(wanted), 'Exact ancestor LAB shared/UUID exclusive FLOCK descriptors required')
    for path in wanted:
        with Path(path).open('a') as probe:
            try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            raise ValueError('Ancestor descriptor does not exclude conflicting lease')
    identity=lambda row:tuple(row[key] for key in ('pid','ppid','pgrp','session','start_ticks'))
    require(process(owner['pid'])['state'] not in ('Z','X') and identity(process(owner['pid']))==identity(owner)
        and [identity(row) for row in ancestry()]==[identity(row) for row in chain], 'Launch ancestor identity changed during ownership verification')
    return dict(schema='e2b_queue_ancestor_lease_witness_v1',launch_PID=owner['pid'],launch_start_ticks=owner['start_ticks'],
        boot_id=launch['boot_id'],launch_argv=argv,rank_PID=os.getpid(),ancestry=chain,lease_descriptors=found,
        conflict_probes_blocked=len(wanted),duplicate_lease_acquisition=False)


def queued_ancestor_leases(output, plan, plan_path, entry_path):
    from gpu_queue import LAB,UUIDS,ROOT
    output=Path(output).resolve();directory=output.parent
    expected=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['lease_provenance']['job_label']
    require(directory==expected and output.name=='worker', 'Exact queued ownership directory')
    # launch.json is written immediately after Popen; rank startup may win that race.
    began=time.monotonic()
    while not (directory/'launch.json').exists() and time.monotonic()-began<3:time.sleep(.02)
    job=json.loads((directory/'job.json').read_text());launch=json.loads((directory/'launch.json').read_text())
    command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(Path(entry_path).resolve()),
        '--run','--plan',str(Path(plan_path).resolve()),'--output','{output}']
    require(job['command']==command and job['label']==plan['lease_provenance']['job_label']
        and job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['dispatch_allowed'] is True
        and job['environment']=={} and job['gpus']==launch['gpus']==list(range(6)), 'Exact full-six queue ownership contract')
    require(launch['job_sha256']==sha(directory/'job.json') and launch['uuids']==plan['uuids']
        and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',')==plan['uuids'], 'Exact source-bound GPU launch')
    preparation=plan['lease_provenance']['preparation_path']
    expected_sources={**plan['source_sha256'],str(Path(plan_path).resolve()):sha(plan_path),preparation:sha(preparation)}
    require(job['source_sha256']==launch['source_sha256']==expected_sources, 'Exact imported source closure for launch ancestor')
    for path in (str(Path(entry_path).resolve()),str(Path(plan_path).resolve())):
        digest=expected_sources[path]
        require(sha(path)==digest and sha(directory/'sources'/digest)==digest, 'Exact worker/plan source archive binding')
    for key,value in plan['resources'].items():require(job[key]==value, 'Queue ownership resource differs: '+key)
    require(sorted(os.sched_getaffinity(0))==launch['cores'] and len(launch['cores'])==26, 'Exact inherited queue CPU affinity')
    wanted={str(LAB/'lease.lock'):'READ',**{str(LAB/'gpu-leases'/f'{UUIDS[i]}.lock'):'WRITE' for i in range(6)}}
    result=ancestor_lock_witness(launch,[part.replace('{output}',str(output)) for part in command],wanted)
    return {**result, 'job_sha256':launch['job_sha256'],'launch_sha256':sha(directory/'launch.json'),
        'plan_sha256':sha(plan_path),'entry_sha256':sha(entry_path),'source_closure_exact':True}
