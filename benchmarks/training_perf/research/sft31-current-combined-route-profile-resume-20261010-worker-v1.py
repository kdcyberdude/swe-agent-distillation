"""Held profiler source tools over Ready V4; no admission or training entrypoint."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import math
from pathlib import Path
import textwrap

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
READY=HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-worker-v4.py'
READY_SHA='bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645'
LEGACY=HERE/'sft31_host_layout_critical_profile_resume_20261008_worker_v3.py'
TRACE_CAP=64*2**20
ARTIFACT_CAP=128*2**20
COMPANION_CAP=4*2**20
CALL_CAP=16384
CPU_ACTIVITIES=['user_annotation']
CUDA_ACTIVITIES=['kernel','gpu_memcpy','gpu_memset','external_correlation','cuda_runtime',
    'cuda_driver','gpu_user_annotation','cuda_sync','cuda_event','overhead']


def require(value,message):
    if not value:raise ValueError(message)


def load_ready():
    require(hashlib.sha256(READY.read_bytes()).hexdigest()==READY_SHA,'Frozen complete combined Ready V4 provider')
    spec=importlib.util.spec_from_file_location('fresh_combined_profile_complete_Ready_V4',READY)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def original_function(path,name):
    source=Path(path).read_text()
    node=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name==name)
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def complete_update_source(source,ready):
    """Reuse existing profiler reindent/export placement, with full inverse checks."""
    fork=original_function(LEGACY,'fork_source')
    inverse=original_function(LEGACY,'inverse_source')
    clear="    clear = '                    _packed_update_clear()\\n'\n    require(source.count(clear) == 1, 'Original packed update clear inverse')\n    return source.replace(clear, '')\n"
    inverse=ready.seams.change(inverse,((clear,'    return source\n'),))
    ns=dict(require=require,ORIGINAL_INSTRUMENT=lambda value:value)
    exec(compile(fork+'\n'+inverse,str(LEGACY)+':exact_complete_update_profiler_scope','exec'),ns)
    full=ns['fork_source'](source)
    require(ns['inverse_source'](full)==source,'Every original tensor/gradient/Adam/reset/sync statement exact')
    before='profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)'
    after='profiled = repetition == 1 and rank in range(6)'
    old='torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,\n                    torch.profiler.ProfilerActivity.CUDA], record_shapes=args.profile_shapes)'
    new="torch.profiler.profile(activities=[{torch.profiler.ProfilerActivity.CPU:"+repr(CPU_ACTIVITIES)+"},{torch.profiler.ProfilerActivity.CUDA:"+repr(CUDA_ACTIVITIES)+"}], record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,with_modules=False,acc_events=False,experimental_config=_profile_config(torch))"
    changed=ready.seams.change(full,((before,after),(old,new)))
    require(changed.replace(after,before,1).replace(new,old,1)==full,'Only all-rank Adam1 sparse diagnostic selector/options')
    return changed,dict(original_sha256=hashlib.sha256(source.encode()).hexdigest(),
        profiled_sha256=hashlib.sha256(changed.encode()).hexdigest(),whole_original_source_inverse=True)


def profile_config(torch):
    return torch._C._profiler._ExperimentalConfig(trace_only=True,disable_external_correlation=False,
        capture_overload_names=False)


def device_partition(roi,events):
    """Disjoint time cells; nested scopes and overlapping streams never add time twice."""
    start,stop=roi
    require(type(start) is int and type(stop) is int and 0<=start<stop,'One bounded integer-nanosecond device ROI')
    allowed={'compute','raw_P2P','FSDP_adapter','comm_unknown','copy','memset','device_unknown'}
    changes={start:[],stop:[]}
    for event in events:
        require(set(event)=={'start_ns','stop_ns','kind'} and event['kind'] in allowed
            and type(event['start_ns']) is int and type(event['stop_ns']) is int
            and event['start_ns']<event['stop_ns'],'Classified actual device intervals only')
        a,b=max(start,event['start_ns']),min(stop,event['stop_ns'])
        if a>=b:continue
        changes.setdefault(a,[]).append((event['kind'],1));changes.setdefault(b,[]).append((event['kind'],-1))
    active={key:0 for key in allowed};cells={};previous=start
    for point in sorted(changes):
        key='+'.join(sorted(kind for kind,count in active.items() if count)) or 'device_idle'
        cells[key]=cells.get(key,0)+point-previous
        for kind,delta in changes[point]:active[kind]+=delta;require(active[kind]>=0,'Matched interval boundary')
        previous=point
    require(not any(active.values()) and sum(cells.values())==stop-start,'Exact disjoint ROI conservation')
    cells={key:value for key,value in cells.items() if value}
    transfer={'raw_P2P','FSDP_adapter','comm_unknown','copy'}
    totals=dict(ROI_ns=stop-start,device_idle_ns=cells.get('device_idle',0))
    totals['compute_union_ns']=sum(value for key,value in cells.items() if 'compute' in key.split('+'))
    totals['transfer_union_ns']=sum(value for key,value in cells.items() if set(key.split('+'))&transfer)
    totals['compute_transfer_overlap_ns']=sum(value for key,value in cells.items() if 'compute' in key.split('+') and set(key.split('+'))&transfer)
    totals['device_busy_union_ns']=stop-start-totals['device_idle_ns']
    return dict(disjoint_cells_ns=cells,**totals)


def scoped_call(registry,owner,name,torch,label,properties,*,descriptor=False):
    """Pass exact arguments/results/errors through; own only temporary observer hooks."""
    had=name in owner.__dict__;prior=owner.__dict__[name] if descriptor else getattr(owner,name)
    callback=prior.__func__ if descriptor else prior
    source=inspect.unwrap(callback)
    location=dict(path=source.__code__.co_filename,line=source.__code__.co_firstlineno,
        code_sha256=hashlib.sha256(source.__code__.co_code).hexdigest())
    def observed(*args,**kwargs):
        require(len(registry['calls'])<CALL_CAP,'Bounded scalar source-correlation observer calls')
        ordinal=len(registry['calls']);scope=f'combined/rank{registry["rank"]}/Adam1/{label}/{ordinal}'
        values=[value for value in (*args,*kwargs.values()) if hasattr(value,'shape') and hasattr(value,'dtype')]
        registry['calls'].append(dict(label=scope,properties=dict(properties),source=location,
            input_metadata=[dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device)) for value in values]))
        with torch.profiler.record_function(scope):return callback(*args,**kwargs)
    replacement=staticmethod(observed) if descriptor else observed
    setattr(owner,name,replacement);registry['restores'].append((owner,name,had,prior,replacement,descriptor))


def restore(registry):
    failures=[]
    for owner,name,had,prior,replacement,descriptor in reversed(registry['restores']):
        current=owner.__dict__.get(name) if descriptor else getattr(owner,name)
        if current is not replacement:
            failures.append(name);continue
        if had:setattr(owner,name,prior)
        else:delattr(owner,name)
    registry['restoration_failures']=failures;registry['restored']=not failures
    require(not failures,'An observer binding changed; retain failed cleanup evidence')


@contextmanager
def observer_context(registry):
    primary=None
    try:yield
    except BaseException as error:primary=error;raise
    finally:
        if registry is not None:
            try:restore(registry)
            except BaseException as secondary:
                if primary is None:raise
                primary.add_note('Profiler observer cleanup: '+str(secondary))


if __name__=='__main__':
    print('{"default_off":true,"dispatch_allowed":false,"framework_imports":0,"GPU_calls":0,"run_bound":false,"scope":"source transformation and bounded observer/accounting tools; reviewed diagnostic runtime/controller binding required"}')
