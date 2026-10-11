"""Default-off same event probe, 1024MiB context allowance and owned cleanup."""
import importlib.util
import os
from pathlib import Path
import signal
import time

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-SFT600-cupti-event-'
def load(name,tag):
    spec=importlib.util.spec_from_file_location(tag,HERE/(PREFIX+name))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
worker=load('probe-worker-v2.py','event_worker2')
old=load('probe-controller-v1.py','frozen_event_controller1')
WORKER=worker.ENTRY


def finalize_owned(processes,handles,summary,output,began,peak_rss,peak_memory,initial,termination,write):
    """Kill owned children first, reap within one2s budget, retain atomic summary.
    TERM/INT handlers already record a flag rather than raising asynchronously.
    SIGKILL/process death can still prevent any Python cleanup or summary.
    """
    errors=[]
    for process in processes.values():
        if process.poll() is None:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            except OSError as error:errors.append(type(error).__name__+': '+str(error))
    deadline=time.monotonic()+2
    for process in processes.values():
        if process.poll() is None:
            try:process.wait(timeout=max(.001,deadline-time.monotonic()))
            except (TimeoutError,old.subprocess.TimeoutExpired,OSError) as error:
                errors.append(type(error).__name__+': '+str(error))
    for handle in handles:
        try:handle.close()
        except OSError as error:errors.append(type(error).__name__+': '+str(error))
    live=[p.pid for p in processes.values() if p.poll() is None]
    if errors or live or termination['signal'] is not None:summary['passed']=False
    summary.update(seconds=time.monotonic()-began,exit_codes={str(i):p.returncode for i,p in processes.items()},
        peak_aggregate_RSS_bytes=peak_rss,
        peak_incremental_GPU_MiB={str(i):peak_memory[i]-initial['gpus'][i]['memory_mib'] for i in range(6)},
        termination_signal=termination['signal'],cleanup_complete=not(errors or live),
        cleanup_errors=errors,unreaped_owned_PIDs=live,
        cleanup_scope='Owned process groups and log handles; no CUDA fences; SIGKILL cannot guarantee summary')
    write(output/'summary.json',summary)


old_final='''    finally:
        for process in processes.values():
            if process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
        for handle in handles:handle.close()
        summary.update(seconds=time.monotonic()-began,exit_codes={str(i):p.returncode for i,p in processes.items()},
            peak_aggregate_RSS_bytes=peak_rss,peak_incremental_GPU_MiB={str(i):peak_memory[i]-initial['gpus'][i]['memory_mib'] for i in range(6)})
        worker.write(output/'summary.json',summary)'''
new_final='''    finally:
        finalize_owned(processes,handles,summary,output,began,peak_rss,peak_memory,initial,termination,base.write)'''
edits=[("<=256,","<=1024,"),
    ("'Incremental256MiB/card event-only budget'","'Incremental1024MiB/card measured-context event-only budget'"),
    ("    def terminated(signum,frame):raise InterruptedError('Probe controller terminated: '+str(signum))",
     "    termination={'signal':None}\n    def terminated(signum,frame):termination['signal']=signum"),
    ("        while True:\n","        while True:\n            worker.require(termination['signal'] is None,'Probe termination requested: '+str(termination['signal']))\n"),
    ("        summary.update(passed=True,","        worker.require(termination['signal'] is None,'Probe termination before completed readout')\n        summary.update(passed=True,"),
    (old_final,new_final)]
main=worker.private(old.main,edits,dict(worker=worker,WORKER=WORKER,__file__=__file__,
    __doc__=__doc__,finalize_owned=finalize_owned))


if __name__=='__main__':main()
