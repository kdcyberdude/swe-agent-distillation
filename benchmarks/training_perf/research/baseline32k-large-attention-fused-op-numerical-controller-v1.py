"""Default-off original seven-FD all6 queue controller; one GPU2 operation."""
import argparse
import ctypes
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent
WORKER=HERE/'baseline32k-large-attention-fused-op-numerical-worker-v1.py'
spec=importlib.util.spec_from_file_location('matched_numerical_worker',WORKER)
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def root_identity(plan, output, launch, job, pid, command):
    worker.require(launch['pid']==pid and launch['command']==command
        and launch['job_sha256']==worker.sha(output.parent/'job.json')
        and launch['source_sha256']==job['source_sha256']==worker.queue_sources(plan)
        and launch['uuids']==plan['GPU_UUIDs'] and launch['gpus']==job['gpus']==list(range(6))
        and job['label']==plan['job_label']
        and launch['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'Actual source-pinned all6 root queued process; no alternate admission')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"fixture_payload_reads":0}');return
    plan=worker.admission(worker.AP)
    worker.require(args.output is not None,'Actual queued output')
    output=args.output.resolve();output.mkdir(exist_ok=False)
    import sys
    sys.path[:0]=[str(HERE),str(HERE.parent)]
    import pm_sft_pcie_controller_v1 as base
    descriptors=base.inherited_leases(base.LAB,plan['GPU_UUIDs'])
    worker.require(len(descriptors)==7 and len(os.sched_getaffinity(0))==worker.EXECUTION['cpu_threads']
        and os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==plan['GPU_UUIDs'],
        'Original inherited labSH/sixUUID EX descriptors and bounded CPU ingress')
    command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(Path(__file__).resolve()),'--run','--output',str(output)]
    root_identity(plan,output,worker.read(output.parent/'launch.json'),worker.read(output.parent/'job.json'),
        os.getpid(),command)
    initial=base.sample(base.LAB)
    graphics={i:{o['pid'] for o in initial['gpus'][i]['owners'] if o['type']=='G'} for i in range(6)}
    for i in range(6):base.owner_gate(initial,i,graphics[i],set())
    began=time.monotonic();parent=os.getpid();process=None;peak_rss=0;peak_gpu=initial['gpus'][2]['memory_mib']
    summary=dict(passed=False,scope='GPU2 matched actual full/tail global dK/dV contraction only',
        owners_before=initial,execution=worker.EXECUTION,whole_training_gain=None,useful_MFU=None,
        numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
        actual_tensor_core_instructions=None)
    cores=sorted(os.sched_getaffinity(0))
    def child():
        os.sched_setaffinity(0,set(cores[:2]))
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=parent:os._exit(1)
    def terminated(signum,frame):raise InterruptedError('Controller terminated: '+str(signum))
    signal.signal(signal.SIGTERM,terminated);signal.signal(signal.SIGINT,terminated)
    with (output/'worker.log').open('x') as log:
        try:
            command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',
                str(worker.AP),'--output',str(output)]
            process=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['GPU_UUIDs'][2],
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdout=log,stderr=subprocess.STDOUT,
                pass_fds=tuple(descriptors.values()),start_new_session=True,preexec_fn=child)
            worker.write(output/'worker.launch.json',dict(pid=process.pid,controller_pid=parent,
                command=command,plan_sha256=worker.sha(worker.AP)))
            os.sched_setaffinity(0,set(cores[2:]))
            while True:
                worker.require(time.monotonic()-began<worker.EXECUTION['controller_seconds'], '110s controller lifetime')
                snapshot=base.sample(base.LAB)
                for rank in range(6):base.owner_gate(snapshot,rank,graphics[rank],{process.pid} if rank==2 else set())
                peak_gpu=max(peak_gpu,snapshot['gpus'][2]['memory_mib'])
                worker.require(peak_gpu-initial['gpus'][2]['memory_mib']<=
                    worker.EXECUTION['GPU_peak_reserved_bytes']/2**20,'4GiB operation device-memory ceiling')
                rss=0
                for pid in (parent,process.pid):
                    path=Path('/proc')/str(pid)/'status'
                    if path.exists():rss+=next((int(s.split()[1])*1024 for s in path.read_text().splitlines()
                        if s.startswith('VmRSS:')),0)
                peak_rss=max(peak_rss,rss)
                worker.require(rss<=worker.EXECUTION['host_RAM_bytes'],'8GiB aggregate actual RSS')
                if process.poll() is not None:break
                time.sleep(.1)
            worker.require(process.returncode==0,'Actual numerical worker failure; retain original log/result')
            receipt=worker.read(output/'worker.result.json')
            worker.require(receipt['passed'] is True and receipt['PID']==process.pid
                and receipt['root_attempt']==plan['root_admission']['attempt_id']
                and receipt['GPU_UUID']==plan['GPU_UUIDs'][2] and receipt['physical_gpu']==2
                and receipt['fixture_manifest']==plan['fixture_manifest'] and receipt['execution']==worker.EXECUTION
                and {r['label'] for r in receipt['completed_cases']}=={'full256','tail'},
                'Both actual fixture executions completed under current admission')
            for row in receipt['completed_cases']:
                worker.require(Path(row['path'])==output/(row['label']+'.result.json')
                    and worker.sha(row['path'])==row['sha256'] and row['incoming_norm_FP32']>0,
                    'Retained actual numerical/timing result identities')
            summary.update(passed=True,worker_result=dict(path=str(output/'worker.result.json'),
                sha256=worker.sha(output/'worker.result.json')),diagnostic_screen_pass=receipt['diagnostic_screen_pass'])
        except BaseException as error:
            summary['error']=type(error).__name__+': '+str(error);raise
        finally:
            if process is not None and process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            summary.update(seconds=time.monotonic()-began,worker_exit_code=None if process is None else process.returncode,
                peak_aggregate_RSS_bytes=peak_rss,peak_incremental_GPU2_MiB=peak_gpu-initial['gpus'][2]['memory_mib'])
            worker.write(output/'summary.json',summary)


if __name__=='__main__':main()
