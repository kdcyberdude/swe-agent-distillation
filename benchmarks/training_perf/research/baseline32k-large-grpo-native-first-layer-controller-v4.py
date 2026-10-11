"""Same diagnostic, with race-tolerant metadata-only sampled cache accounting."""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType,SimpleNamespace
origin=__import__('baseline32k-large-grpo-native-first-layer-controller-v3')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-first-layer-controller-v3')
runtime=SimpleNamespace(**dict(vars(prior.runtime),
    PREP=HERE/'baseline32k-large-grpo-native-first-layer-PREP-v4.json',
    AP=HERE/'baseline32k-large-grpo-native-first-layer-admitted-v4.json'))
ENTRY=Path(__file__).resolve()
for name in ('validate','source_admission','leases','cleanup_rpc','native_execute','execute','main'):
    function=getattr(prior,name)
    globals()[name]=FunctionType(function.__code__,globals(),name,function.__defaults__)
environment=prior.environment

def cache_bytes(path):
    pending=[Path(path)];total=files=0
    while pending:
        directory=pending.pop()
        try:entries=os.scandir(directory)
        except FileNotFoundError:continue
        with entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):pending.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        total+=entry.stat(follow_symlinks=False).st_size;files+=1
                except FileNotFoundError:continue
    return total,files
native_budget=prior.cache_budget.__wrapped__
cache_budget=contextmanager(FunctionType(native_budget.__code__,globals(),'cache_budget',native_budget.__defaults__))
if __name__=='__main__':main()
