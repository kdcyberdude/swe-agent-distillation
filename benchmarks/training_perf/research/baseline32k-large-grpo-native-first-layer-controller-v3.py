"""Owned auxiliary-cache watchdog; native arithmetic and lease gates unchanged."""
from contextlib import contextmanager
from pathlib import Path
import signal
import threading
from types import FunctionType
origin=__import__('baseline32k-large-grpo-native-first-layer-controller-v2')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-controller-v2')
runtime=__import__('baseline32k-large-grpo-native-first-layer-runtime-v3')
ENTRY=Path(__file__).resolve()
for name in ('validate','source_admission','leases','cleanup_rpc','main'):
    function=getattr(prior,name)
    globals()[name]=FunctionType(function.__code__,globals(),name,function.__defaults__)
native_execute=FunctionType(prior.execute.__code__,globals(),'native_execute',prior.execute.__defaults__)
native_environment=prior.environment
def environment(output):
    rpc,identity=native_environment(output)
    os.environ['CUDA_CACHE_PATH']=str(Path(output)/'cache/cuda')
    return rpc,identity

def cache_bytes(path):
    pending=[Path(path)];total=files=0
    while pending:
        directory=pending.pop()
        if not directory.exists():continue
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total+=entry.stat(follow_symlinks=False).st_size;files+=1
    return total,files

@contextmanager
def cache_budget(output,budget=None,interval=0.5):
    require(threading.current_thread() is threading.main_thread(),'Owned controller signal handler on main thread')
    output=Path(output)
    limit=runtime.operation()['fresh_cache_budget_bytes'] if budget is None else budget
    stopped=threading.Event();observed=dict(bytes=0,files=0,over_budget=False)
    def interrupted(signum,frame):raise RuntimeError('Owned auxiliary cache budget exceeded; sampled enforcement permits overshoot')
    previous=signal.signal(signal.SIGUSR1,interrupted)
    def observe():
        while not stopped.wait(interval):
            try:
                size,count=cache_bytes(output/'cache')
                observed.update(bytes=size,files=count,over_budget=size>limit)
                if size>limit:
                    write(output/'cache-budget-exceeded.json',dict(checked_at_UTC=runtime.utc(),
                        observed_bytes=size,budget_bytes=limit,observed_overshoot_bytes=size-limit,
                        enforcement='Sampled metadata observation; no hard filesystem quota.'))
                    os.kill(os.getpid(),signal.SIGUSR1);return
            except BaseException as exc:
                observed['observer_error']=str(exc)[:1000]
                os.kill(os.getpid(),signal.SIGUSR1);return
    observer=threading.Thread(target=observe,name='owned-auxiliary-cache-budget',daemon=True)
    observer.start()
    try:yield observed
    finally:
        stopped.set();observer.join(timeout=2)
        signal.signal(signal.SIGUSR1,previous)
        if output.exists():
            size,count=cache_bytes(output/'cache')
            write(output/'cache-budget-closure.json',dict(checked_at_UTC=runtime.utc(),
                budget_bytes=limit,final_bytes=size,final_regular_files=count,sampled_last=observed,
                observation_interval_seconds=interval,observer_stopped=not observer.is_alive(),
                enforcement='Sampled watchdog with possible overshoot; original queue cleanup retains failed output.'))

def execute(output):
    with cache_budget(output):return native_execute(output)
if __name__=='__main__':main()
