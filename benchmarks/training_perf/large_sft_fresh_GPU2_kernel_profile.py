"""One warmed GPU2 kernel trace of the unchanged current two-update recipe.

CUDA activities cover the first measured update. CPU operations and labels
cover only eight document2 backward packets. Shapes/stacks/memory recording
are disabled. Instrumented timings cannot promote a performance candidate.
"""
from contextlib import contextmanager
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_async_diagnostic_model as parent
except ImportError:
    import large_sft_fresh_async_diagnostic_model as parent

base=parent.base
roots=parent.owned_rank.__globals__['anchors'].roots
codec=roots.cache.parent.codec
POLICY=dict(rank=2,repetition=1,CPU_document=2,CPU_backward_starts=list(range(24*1024,32*1024,1024)),
    record_shapes=False,with_stack=False,profile_memory=False,with_flops=False,CUDA_continuous_entire_update=True)
PROFILER=None
CPU_ENABLED=False
WINDOWS=0
RESTORES=[]
PROOF=None


def patch(obj,name,replacement):
    RESTORES.append((obj,name,name in vars(obj),getattr(obj,name)));setattr(obj,name,replacement)


def restore():
    while RESTORES:
        obj,name,owned,original=RESTORES.pop()
        if owned:setattr(obj,name,original)
        else:delattr(obj,name)


def annotated(original,label):
    def call(*args,**kwargs):
        if not CPU_ENABLED:return original(*args,**kwargs)
        import torch
        with torch.profiler.record_function(label(*args,**kwargs)):return original(*args,**kwargs)
    return call


@contextmanager
def annotations():
    assert not RESTORES
    cache=parent.pilot.Cache
    patch(cache,'matmul',annotated(cache.matmul,lambda self,torch,incoming,weight,spec:
        f"SFT_frozen_VJP[L={spec['layer']},kind={spec['stem'].split('.')[-1]},M={incoming.shape[0]},N={weight.shape[0]},K={weight.shape[1]}]"))
    patch(cache,'decode',annotated(cache.decode,lambda self,spec:f"SFT_weight_decode[L={spec['layer']},kind={spec['stem'].split('.')[-1]}]"))
    for name in ('read_host','read_encoded'):
        patch(roots.Roots,name,annotated(getattr(roots.Roots,name),lambda self,state,start,names,kind=name:
            f"SFT_{kind}[L={state.root_index},start={start},fields={','.join(names)}]"))
    patch(codec,'encode',annotated(codec.encode,lambda torch,value:f'SFT_integer_MLP_encode[values={value.numel()}]'))
    try:yield
    finally:restore()


def start(scope):
    global PROFILER
    assert PROFILER is None and PROOF is None and WINDOWS==0 and not CPU_ENABLED
    torch=scope['torch']
    assert torch.__version__=='2.13.0+cu130' and torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
    PROFILER=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,with_stack=False,profile_memory=False,with_flops=False)
    PROFILER.start();PROFILER.toggle_collection_dynamic(False,[torch.profiler.ProfilerActivity.CPU])


def selected(repetition,phase,document,start):
    return repetition==POLICY['repetition'] and phase=='backward' and document==POLICY['CPU_document'] and start in POLICY['CPU_backward_starts']


def timed(original,execution,phase,document,start,end,operation,*args):
    global CPU_ENABLED,WINDOWS
    if PROFILER is None or not selected(execution.repetition,phase,document,start):return original(phase,document,start,end,operation,*args)
    assert not CPU_ENABLED
    import torch
    activities=[torch.profiler.ProfilerActivity.CPU]
    PROFILER.toggle_collection_dynamic(True,activities);CPU_ENABLED=True;WINDOWS+=1
    try:
        with torch.profiler.record_function(f'SFT_packet[phase={phase},document={document},start={start}]'):
            return original(phase,document,start,end,operation,*args)
    finally:CPU_ENABLED=False;PROFILER.toggle_collection_dynamic(False,activities)


native_execution=parent.worker.__globals__['_make_execution']


def make_execution(scope):
    execution=native_execution(scope)
    if scope['rank']==2:
        original=execution.timed
        execution.timed=lambda phase,document,start,end,operation,*args:timed(original,execution,phase,document,start,end,operation,*args)
    return execution


def stop(scope):
    global PROFILER,PROOF
    assert PROFILER is not None and WINDOWS==8 and not CPU_ENABLED and PROOF is None
    PROFILER.stop();directory=scope['output'];trace=directory/'rank2.current-kernels.json';PROFILER.export_chrome_trace(str(trace))
    assert 0<trace.stat().st_size<=3*2**30,'Retain oversized trace; no unchanged retry'
    table=[dict(name=row.key,calls=row.count,CPU_total_us=row.cpu_time_total,self_CPU_us=row.self_cpu_time_total,
        device_total_us=row.device_time_total,self_device_us=row.self_device_time_total) for row in PROFILER.key_averages()]
    table.sort(key=lambda row:row['self_device_us'],reverse=True);path=directory/'rank2.current-kernel-table.json'
    base.write(path,dict(policy=POLICY,operators=table,scope='Nested operator times overlap. Raw kernel/copy trace intervals are authoritative.'))
    PROOF=dict(policy=POLICY,stopped=True,CPU_annotation_windows=WINDOWS,trace=dict(path=str(trace),sha256=base.sha(trace)),
        operator_table=dict(path=str(path),sha256=base.sha(path)),bytes=trace.stat().st_size,
        record_shapes_retains_inputs_disabled=True,MFU_qualified=False,performance_promotion_allowed=False)
    PROFILER=None;scope['report']['GPU2_kernel_profile']=PROOF


def record_profile(scope):
    if scope['rank']==2 and scope['repetition']==1:stop(scope)
    parent.record_profile(scope)
    if scope['rank']==2 and scope['repetition']==0:start(scope)


worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,'_record_stage_profile':record_profile},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
outer=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')


def rank_main(plan,output):
    if int(os.environ['LOCAL_RANK'])!=2:return outer(plan,output)
    try:
        with annotations():outer(plan,output)
        assert PROOF is not None and PROFILER is None and not RESTORES
    finally:
        if PROFILER is not None:base.write(Path(output)/'rank2.kernel-profile-incomplete.json',dict(stopped=False,hooks_restored=not RESTORES,
            reason='Preserve original failed-peer cleanup; do not block on profiler stop'))


METADATA={'kernel_profile_control_plan','kernel_profile_control_readout','kernel_profile_policy'}


def validate_plan(plan):
    reference=parent.pilot.parent.parent.parent.reference
    previous=reference(plan['kernel_profile_control_plan']);parent.validate_plan(previous)
    allowed=parent.IDENTITY|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Profiler must preserve training math, cache placement, objective, all diagnostics and caps'
    assert plan['kernel_profile_policy']==POLICY
    control=reference(plan['kernel_profile_control_readout']);assert control['passed'] and control['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
    checked=parent.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
