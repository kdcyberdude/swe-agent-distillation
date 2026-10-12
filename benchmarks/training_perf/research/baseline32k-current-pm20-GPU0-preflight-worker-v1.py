"""Default-off fresh-boot GPU0-only passive PM20 integrity check; no workload."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as XML

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LAB=ROOT/'grpo_workstation_lab/orchestration'
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
BOOT='a5adb866-dc27-4b75-85d1-e51646ddc9ec'
BUILD=HERE/'baseline32k-pm20-collector-v1-build'
BINARY=BUILD/'baseline32k-pm20-collector-v1'
BINARY_SHA='2744ff5cfaa566fd630d484700bbfabb6fadf746e7674ff4da4e72992801fcfd'
METRICS=['dram__bytes_op_read.sum','dram__bytes_op_write.sum','dram__bytes.sum','pcie__read_bytes.sum','pcie__write_bytes.sum']
MAX_METADATA=64*2**20
LIBRARIES=['/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64/libcupti.so.13.4',
    '/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so',
    '/usr/lib/x86_64-linux-gnu/libcuda.so.1','/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1']

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
    return digest.hexdigest()

def stat_identity(path):
    value=Path(path).stat();return dict(dev=value.st_dev,inode=value.st_ino,size=value.st_size,mtime_ns=value.st_mtime_ns)

def held_fd(fd,path,mode):
    """Validate THIS inherited OFD; another owner's flock cannot satisfy this gate."""
    path=Path(path);actual=os.fstat(fd);expected=path.stat()
    assert os.readlink('/proc/self/fd/'+str(fd))==str(path)
    assert (actual.st_dev,actual.st_ino)==(expected.st_dev,expected.st_ino)
    matches=[]
    for line in Path('/proc/self/fdinfo/'+str(fd)).read_text().splitlines():
        fields=line.split()
        if len(fields)<9 or fields[0]!='lock:' or fields[2:4]!=['FLOCK','ADVISORY']:continue
        major,minor,inode=fields[6].split(':')
        if (int(major,16),int(minor,16),int(inode))==(os.major(actual.st_dev),os.minor(actual.st_dev),actual.st_ino) and fields[4]==mode and fields[7:9]==['0','EOF']:
            matches.append(dict(fd=fd,mode=mode,broker_pid=int(fields[5]),dev=actual.st_dev,inode=actual.st_ino))
    assert len(matches)==1, 'Selected inherited descriptor does not itself hold '+mode
    with path.open('r') as probe:
        try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise AssertionError('Conflicting lease not excluded')
    return matches[0]

def inherited_gpu0_fds():
    paths={str(LAB/'lease.lock'):'READ',str(LAB/'gpu-leases'/(UUID+'.lock')):'WRITE'}
    found={path:[] for path in paths}
    for entry in Path('/proc/self/fd').iterdir():
        try:target=os.readlink(entry)
        except FileNotFoundError:continue
        if target in found:found[target].append(int(entry.name))
    assert all(len(values)==1 for values in found.values()), 'Exactly two canonical inherited OFDs required'
    return {path:held_fd(values[0],path,paths[path]) for path,values in found.items()}

def gpu0_snapshot():
    raw=subprocess.check_output(['nvidia-smi','--id='+UUID,'-q','-x'],text=True,timeout=3)
    document=XML.fromstring(raw);gpus=document.findall('gpu');assert len(gpus)==1 and gpus[0].findtext('uuid')==UUID
    gpu=gpus[0];owners=[dict(pid=int(p.findtext('pid')),type=p.findtext('type'),name=p.findtext('process_name')) for p in gpu.findall('processes/process_info')]
    assert all(row['type'] in ('G','C','C+G') for row in owners)
    state=json.loads((LAB/'state.json').read_text());assert state.get('active_lab_jobs')==[], 'Original collector active-job predicate preserved'
    return dict(gpus={0:dict(uuid=UUID,owners=owners,memory_mib=int(gpu.findtext('fb_memory_usage/used').split()[0]))},active_lab_jobs=[],monotonic_ns=time.monotonic_ns())

def queue_gate(output,admission,admission_path):
    job=output.parent;assert output.name=='worker' and job.name==admission['queue_label']
    until=time.monotonic()+5
    while not (job/'launch.json').exists() and time.monotonic()<until:time.sleep(.02)
    raw=(job/'job.json').read_bytes();queued=json.loads(raw);launch=json.loads((job/'launch.json').read_text())
    assert launch['pid']==os.getpid() and launch['job_sha256']==hashlib.sha256(raw).hexdigest()
    assert queued['gpus']==[0] and queued['kind']=='diagnostic' and queued['cpu_threads']==2 and queued['timeout_seconds']==90 and queued['max_ram_gib']==2
    assert launch['uuids']==[UUID] and launch['boot_id']==BOOT and launch['source_sha256']==queued['source_sha256']
    assert queued['source_sha256'][str(admission_path)]==sha(admission_path)
    assert queued['source_sha256'][str(Path(__file__).resolve())]==admission['worker_sha256']==sha(__file__)
    cores=set(os.sched_getaffinity(0));assert cores==set(launch['cores']) and len(cores)==2 and cores<=set(range(26))
    assert all(queued['source_sha256'][path]==digest for path,digest in admission['source_sha256'].items())
    return dict(job_sha256=launch['job_sha256'],actual_queue_PID=os.getpid(),CPU_ids=sorted(cores),GPU_indices=[0],UUIDs=[UUID])

def runtime_identity(admission):
    assert admission['schema']=='baseline32k_current_pm20_GPU0_admission_v1'
    assert admission['boot_id']==BOOT==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    driver=Path('/proc/driver/nvidia/version').read_bytes();assert b'615.71.09' in driver and hashlib.sha256(driver).hexdigest()==admission['loaded_driver_sha256']
    assert admission['worker_sha256']==sha(__file__) and admission['binary_sha256']==BINARY_SHA==sha(BINARY)
    for path,digest in admission['source_sha256'].items():assert sha(path)==digest,path
    fingerprints=admission['library_fingerprints'];assert len(fingerprints)==4 and {item['path'] for item in fingerprints}==set(LIBRARIES)
    for item in fingerprints:
        assert str(Path(item['path']).resolve())==item['real_path']
        assert stat_identity(item['real_path'])==item['stat'] and sha(item['real_path'])==item['sha256']
    return dict(boot_id=BOOT,loaded_driver_sha256=admission['loaded_driver_sha256'],binary_sha256=BINARY_SHA,library_fingerprints=fingerprints)

def process_start(pid):
    return int(Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()[19])

def stop_owned(process,start):
    if process is None or process.poll() is not None:return
    assert process_start(process.pid)==start and os.getpgid(process.pid)==process.pid
    os.killpg(process.pid,signal.SIGTERM)
    try:process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        assert process_start(process.pid)==start and os.getpgid(process.pid)==process.pid
        os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=3)

def run(output,admission_path):
    worker_began=time.monotonic()
    assert os.environ.get('BASELINE32K_CURRENT_PM20_GPU0_ROOT_ALLOWED')=='1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==UUID
    admission_path=admission_path.resolve();admission=json.loads(admission_path.read_text())
    ingress=queue_gate(output,admission,admission_path);identity=runtime_identity(admission);leases=inherited_gpu0_fds()
    output.mkdir(exist_ok=False);directory=output/'gpu0';directory.mkdir()
    sys.path[:0]=[str(HERE),str(HERE.parent)]
    import pm_sft_pcie_controller_v1 as base
    import pm_pcie_calibration_readout_v1 as five
    import sft_pm_prefix_readout_v5 as strict
    before=gpu0_snapshot();graphics={row['pid'] for row in before['gpus'][0]['owners'] if row['type']=='G'}
    assert graphics, 'Existing collector needs a nonempty declared graphics-PID allowance'
    base.owner_gate(before,0,graphics,set())
    begun=time.monotonic();process=None;start=None;handles=[]
    report=dict(schema='baseline32k_current_pm20_GPU0_actual_v1',passed=False,closed=False,ingress=ingress,identity=identity,inherited_FD_ownership=leases,
        owners_before=before,physical_GPU=0,UUID=UUID,scope='GPU0-only passive ten-second devicewide counter/owner/integrity readiness, no workload, training MFU, bandwidthbaseline, wire or calibration claim.',
        MFU=None,training_DRAM_bandwidth=None,PCIe_wire_bandwidth=None,all6_GB202_readiness_qualified=False)
    def interrupted(signum,*args):raise InterruptedError('Bounded passivecounter signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        stdout=(directory/'capture.jsonl').open('x');stderr=(directory/'capture.stderr').open('x');handles=[stdout,stderr]
        fds=[leases[str(LAB/'lease.lock')]['fd'],leases[str(LAB/'gpu-leases'/(UUID+'.lock'))]['fd']]
        command=[str(BINARY),'--collect','gb202','0',*map(str,fds),','.join(map(str,sorted(graphics))),'10',str(directory)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,LD_LIBRARY_PATH=str(BUILD)+':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64')
        process=subprocess.Popen(command,env=env,stdout=stdout,stderr=stderr,pass_fds=tuple(fds),start_new_session=True)
        start=process_start(process.pid);report.update(command=command,collector_PID=process.pid,collector_start_ticks=start)
        actual_maps=set();owner_checks=0
        while process.poll() is None:
            assert time.monotonic()-worker_began<50, 'Passive worker reserves cleanup within60s'
            assert sum(p.stat().st_size for p in directory.iterdir() if p.suffix!='.bin')<=MAX_METADATA
            base.resource_gate(os.getpid(),process,set(ingress['CPU_ids']),rss_cap=2*2**30,cpu_cap=120)
            snapshot=gpu0_snapshot();base.owner_gate(snapshot,0,graphics,set(),collector_pid=process.pid);owner_checks+=1
            maps=Path('/proc/'+str(process.pid)+'/maps')
            try:
                for line in maps.read_text().splitlines():
                    fields=line.split(maxsplit=5)
                    if len(fields)==6 and fields[5].startswith('/') and not fields[5].endswith(' (deleted)'):
                        actual_maps.add(str(Path(fields[5]).resolve()))
            except FileNotFoundError:pass
            time.sleep(.25)
        assert process.returncode==0, 'Existing collector rejected passive currentboot capture; retain logs'
        for handle in handles:handle.flush()
        rows=[json.loads(line) for line in (directory/'capture.jsonl').read_text().splitlines()]
        samples=five.validate_raw_five(rows);_,summary,config=strict.capture_integrity(five.projected_dram(rows))
        assert config['chip']=='gb202' and [row['name'] for row in rows if row['type']=='metric']==METRICS
        assert all(row['unit']=='byte' and row['scope']=='device' for row in rows if row['type']=='metric')
        assert sha(directory/'counter-image-before-final.bin')==sha(directory/'counter-image.bin')
        target=next(row for row in rows if row['type']=='target');assert target['uuid']==UUID and target['physical_index']==0 and target['period_ns']==20000000
        required={item['real_path'] for item in admission['library_fingerprints']};assert required<=actual_maps, 'Actual collector loaded-library map incomplete'
        report.update(counter_checks=dict(samples_including_guard0=len(samples),all_five_online_final_equal=True,counter_summary=summary,alignment=strict.clock_alignment(rows),target=target,config=config),
            actual_loaded_library_paths=sorted(required),owner_checks=owner_checks,passed=True)
    except BaseException as exc:
        report.update(error=type(exc).__name__+': '+str(exc)[:4096])
    finally:
        try:
            stop_owned(process,start)
            after=gpu0_snapshot();base.owner_gate(after,0,graphics,set())
            report.update(owners_after=after,cleanup_verified=True)
        except BaseException as exc:report.update(passed=False,cleanup_verified=False,cleanup_error=type(exc).__name__+': '+str(exc)[:4096])
        for handle in handles:handle.close()
        report.update(owned_collector_reaped=process is None or process.returncode is not None,collector_exit_code=process.returncode if process else None,
            closed=True,seconds=time.monotonic()-begun,worker_seconds=time.monotonic()-worker_began,metadata_bytes=sum(p.stat().st_size for p in directory.iterdir() if p.suffix!='.bin'))
        if report['metadata_bytes']>MAX_METADATA:report.update(passed=False,metadata_budget_exceeded=True)
        base.write(output/'summary.json',report)
    print(json.dumps(dict(passed=report['passed'],summary=str(output/'summary.json'),seconds=report['seconds'])))
    return 0 if report['passed'] else 1

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--admission',type=Path);args=p.parse_args()
    if args.run:raise SystemExit(run(args.output,args.admission))
    print('{"default_off":true,"GPU_DSO_Docker_AP_queue_calls":0,"physical_GPU":0,"workload":false}')
