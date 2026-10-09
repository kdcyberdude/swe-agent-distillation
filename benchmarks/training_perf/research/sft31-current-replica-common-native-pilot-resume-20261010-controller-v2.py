"""One inherited full-six lease; two saved terminal states on a shared native scorer."""
import argparse
import ctypes
from datetime import datetime,timezone
import hashlib
import json
import mmap
import os
from pathlib import Path
import secrets
import signal
import subprocess
import time

from importlib.util import module_from_spec,spec_from_file_location
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX="sft31-current-replica-common-native-pilot-resume-20261010-"
PREP=HERE/(PREFIX+'preparation-v2.json');AP=HERE/(PREFIX+'admitted-plan-v2.json')
def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def write(path,data):
    with Path(path).open('x') as stream:json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n')
def admission(path):
    spec=spec_from_file_location('_terminal_shared_native_worker_v2',HERE/(PREFIX+'worker-v2.py'))
    module=module_from_spec(spec);spec.loader.exec_module(module)
    return module.admission(path)


def file_residency(path):
    size=Path(path).stat().st_size;page=os.sysconf('SC_PAGE_SIZE');pages=(size+page-1)//page
    with Path(path).open('rb') as stream:
        mapping=mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_COPY)
        try:
            marker=ctypes.c_char.from_buffer(mapping);address=ctypes.addressof(marker);del marker
            vector=(ctypes.c_ubyte*pages)();libc=ctypes.CDLL(None,use_errno=True)
            require(libc.mincore(ctypes.c_void_p(address),ctypes.c_size_t(size),vector)==0,'Read-only checkpoint residency observation')
            resident=sum(bool(v&1) for v in vector)
        finally:mapping.close()
    return {'bytes':size,'pages':pages,'resident_pages':resident,'all_pages_resident':resident==pages}


def condition_checkpoint(plan):
    path=Path(plan['checkpoint_identity']['path']);stat=path.stat();identity=plan['checkpoint_identity']
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==identity['stat'],'Immutable checkpoint stat before warm conditioning')
    with path.open('rb') as stream:
        size=int.from_bytes(stream.read(8),'little');require(0<size<=16*2**20,'Bounded original checkpoint header')
        require(hashlib.sha256(stream.read(size)).hexdigest()==identity['header_sha256'],'Original checkpoint header')
    before=file_residency(path);began=time.monotonic();count=0
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*2**20),b''):
            count+=len(block);require(time.monotonic()-began<=60,'Bounded per-arm checkpoint conditioning60s')
    after=file_residency(path);stat=path.stat()
    require(count==identity['bytes'] and after['all_pages_resident']
            and [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==identity['stat'],'Matched fully resident immutable original checkpoint')
    return {'before':before,'after':after,'bytes_read':count,'wall_seconds':time.monotonic()-began,
            'scope':'File-specific warm page-cache cohort; outside child whole-job and board-energy intervals. No global cache eviction or checkpoint mutation.'}


def controller(output):
    plan=admission(AP)
    import pm_sft_controller_v1 as lifetime
    from gpu_queue import LAB,sample
    from energy import BoardEnergy
    uuids=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');cores=set(os.sched_getaffinity(0))
    require(uuids==plan['GPU_UUIDs']==list(lifetime.UUIDS) and len(cores)==24,'Exact original cached6 physical allocation')
    descriptors=lifetime.inherited_leases(LAB,uuids);outer=output.parent
    require(outer==ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['job_label'] and output.name=='worker','Actual atomic queued pair output')
    wait_started=time.monotonic()
    while not (outer/'launch.json').exists() and time.monotonic()-wait_started<3:time.sleep(.02)
    launch=read(outer/'launch.json');job=read(outer/'job.json')
    expected=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(__file__).resolve()),'--run','--plan',str(AP),'--output',str(output)]
    require(launch['pid']==os.getpid() and launch['command']==expected and sha(outer/'job.json')==launch['job_sha256']
            and job['source_sha256']==launch['source_sha256']=={**plan['source_sha256'],str(AP):sha(AP)},'Actual queued controller source/argv')
    require(job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['gpus']==list(range(6))
            and job['cpu_threads']==24 and job['worker_threads']==4 and job['max_ram_gib']==208
            and job['timeout_seconds']==720 and job['max_gpu_memory_mib']==plan['budget']['GPU_memory_MiB'],
            'Exact exclusive comparison and inherited original resource limits')
    snapshot=sample(LAB)
    require(not snapshot['active_lab_jobs'] and all(all(p['type']=='G' for p in snapshot['gpus'][i]['owners']) for i in range(6)),
            'No foreign compute owners; existing graphics retained')
    baseline={i:snapshot['gpus'][i]['memory_mib'] for i in range(6)}
    output.mkdir(exist_ok=False);write(output/'executed-plan.json',plan)
    process,active,config=None,None,None;began=time.monotonic();results=[];peak_rss=0;peak_board={i:0 for i in range(6)}
    board=BoardEnergy(uuids);controller_pid=os.getpid()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(InterruptedError('Atomic cached6 pair interrupted')))
    signal.signal(signal.SIGINT,lambda *_:(_ for _ in ()).throw(InterruptedError('Atomic cached6 pair interrupted')))
    primary=None
    try:
        for mode in ('candidate',):
            active=output/mode;active.mkdir();conditioning=condition_checkpoint(plan)
            write(active/'checkpoint-conditioning.json',conditioning)
            config={'token':secrets.token_hex(24),'mode':mode,'uuids':uuids,'outer_plan_sha256':sha(AP),'outer_job':str(outer)}
            write(active/'config.json',config)
            command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
                     str(HERE/(PREFIX+'worker-v2.py')),'--run','--plan',str(AP),
                     '--mode',mode,'--output',str(active)]
            start=time.monotonic();energy_start=board.snapshot();started=datetime.now(timezone.utc).isoformat()
            with (active/'launcher.log').open('x') as log:
                process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(descriptors.values()),
                                         start_new_session=True,preexec_fn=lambda:lifetime.child_caps(cores,controller_pid))
                write(active/'launch.json',{'started_utc':started,'pid':process.pid,'command':command,
                      'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'controller_pid':os.getpid(),
                      'outer_plan_sha256':sha(AP),'cores':sorted(cores),'uuids':uuids})
                while process.poll() is None:
                    require(time.monotonic()-start<=630 and time.monotonic()-began<=690,'Original child and atomic pair deadlines')
                    pids={process.pid}
                    for f in active.glob('rank*.boot.json'):
                        boot=read(f)
                        if boot['token']==config['token'] and lifetime.descendant(boot['pid'],process.pid):pids.add(boot['pid'])
                    rss=lifetime.process_usage(os.getpid(),cores)[0]+sum(lifetime.process_usage(pid,cores)[0] for pid in pids)
                    peak_rss=max(peak_rss,rss);require(rss<=208*2**30,'Original total208GiB RSS bound including detached rank sessions')
                    current=sample(LAB);require(not current['active_lab_jobs'],'Foreign lab operation during comparison')
                    for i in range(6):
                        g=current['gpus'][i];require(all(p['type']=='G' or p['pid'] in pids for p in g['owners']),'Foreign compute owner during matched pair')
                        peak_board[i]=max(peak_board[i],g['memory_mib']-baseline[i])
                        require(peak_board[i]<=plan['budget']['GPU_memory_MiB'][str(i)],'Original per-GPU NVML increment cap')
                    require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=2*2**30,'Bounded2GiB retained pair artifacts')
                    time.sleep(1)
            lifetime.stop_rank_groups(active,config,process.pid)
            ended=datetime.now(timezone.utc).isoformat();energy=board.interval(energy_start,board.snapshot())
            receipt={'mode':mode,'started_utc':started,'finished_utc':ended,'exit_code':process.returncode,
                     'whole_child_wall_seconds':time.monotonic()-start,'checkpoint_conditioning':conditioning,
                     'complete_child_board_energy':energy,'energy_scope':'All six selected boards during child launch-to-exit/cleanup; includes existing graphics/idle, excludes CPU/RAM/PSU and checkpoint conditioning.',
                     'command':command,'plan_SHA256':sha(AP),'source_snapshot_scope':'Immutable queue archive is shared by both arms'}
            write(active/'receipt.json',receipt);results.append(receipt)
            require(process.returncode==0,'Original six-update child failed: '+mode)
            require(all((active/f'common-native-saved-quality-rank{i}.json').exists() for i in range(6))
                    and all((active/f'common-native-{label}.json').exists() for label in ('control','candidate')),'Complete shared native terminal-only scoring outputs')
            rows=[read(active/f'common-native-saved-quality-rank{i}.json') for i in range(6)]
            require(all(row['status']=='TERMINAL_ONLY_COMMON_NATIVE_SCORE_COMPLETED_PENDING_CPU_PILOT_QUALIFICATION'
                        and row['allocator_baseline_restored'] is True and row['training_updates']==0
                        and row['optimizer_constructed'] is False and row['backward_calls']==0 for row in rows),'Actual completed six-rank scorer and strict owned cleanup')
        write(output/'result.json',{'status':'SHARED_NATIVE_TERMINAL_ONLY_SCORER_COMPLETED_PENDING_CPU_PILOT_QUALIFICATION',
              'arm_receipts':results,'order':['candidate'],'terminal_state_order':['control','candidate'],
              'controller_seconds':time.monotonic()-began,'peak_tree_RSS_bytes':peak_rss,'peak_board_increment_MiB':peak_board,
              'training_updates':0,'optimizer_constructed':False,'backward_calls':0,
              'shared_original_native_policy':True,'physical_forward_calls':96,'real_examples_per_state':44,
              'training_quality_qualified':False,'numerical_qualified':False,'performance_promotion':False,
              'broader_quality_qualified':False,'time_to_equivalent_quality':None,'physics_ceiling':False,
              'limits':'Terminal saved-adapter common-native NLL only. Original .01nat point and upper95 repo bootstrap require separate CPU analysis. No new training, convergence or sustained performance qualification.'})
    except BaseException as error:
        primary=error
        raise
    finally:
        cleanup_errors=[]
        if process is not None:
            operations=[]
            if active and config:operations.append(('rank_groups',lambda:lifetime.stop_rank_groups(active,config,process.pid)))
            operations.append(('child',lambda:lifetime.stop(process)))
            for stage,operation in operations:
                try:operation()
                except BaseException as error:
                    cleanup_errors.append(error)
                    if primary is not None:primary.add_note(stage+': '+type(error).__name__+': '+str(error))
        if cleanup_errors and primary is None:
            for error in cleanup_errors[1:]:cleanup_errors[0].add_note(type(error).__name__+': '+str(error))
            raise cleanup_errors[0]


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole controller690s before hashes/import/init/score/cleanup')))
    signal.alarm(690)
    try:
        require(a.plan==AP and a.output,'Exact admitted controller route');controller(a.output)
    finally:signal.alarm(0)


if __name__=='__main__':main()
