"""One warmed GPU3 kernel trace of the unchanged native31 host-relay recipe.

Keep training, storage, transport and caps. Capture the first measured update
on one rank, without tensor shapes/stacks/memory profiling or retained inputs.
Annotated frozen VJPs, weight decoding and host/encoded field reads separate
compute from traffic. Instrumented clocks cannot promote MFU or a candidate.
"""
from contextlib import contextmanager
import os
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_root_anchor_cache as roots
    from . import large_sft_marlin_resource_prepare as checkpoint
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_root_anchor_cache as roots
    import large_sft_marlin_resource_prepare as checkpoint

base=parent.base
POLICY=dict(rank=3,repetition=1,record_shapes=False,with_stack=False,
    profile_memory=False,with_flops=False,activities=['CPU','CUDA'],
    CPU_document=2,CPU_backward_starts=list(range(24*1024,32*1024,1024)))
ACTIVE=False
CPU_ENABLED=False
WINDOWS=0
PROFILER=None
RESTORES=[]
PROOF=None


def patch(obj,name,replacement):
    RESTORES.append((obj,name,name in vars(obj),getattr(obj,name)))
    setattr(obj,name,replacement)


def restore_to(index):
    while len(RESTORES)>index:
        obj,name,owned,original=RESTORES.pop()
        if owned:setattr(obj,name,original)
        else:delattr(obj,name)


def annotated(original,label):
    def operation(*args,**kwargs):
        if not CPU_ENABLED:return original(*args,**kwargs)
        import torch
        with torch.profiler.record_function(label(*args,**kwargs)):
            return original(*args,**kwargs)
    return operation


@contextmanager
def owner_annotations():
    assert not ACTIVE and PROFILER is None and not RESTORES
    cache=parent.parent.resident.Cache
    def matmul_label(self,torch,incoming,weight,spec):
        return f"SFT_frozen_VJP[L={spec['layer']},kind={spec['stem'].split('.')[-1]},M={incoming.shape[0]},N={weight.shape[0]},K={weight.shape[1]}]"
    def decode_label(self,spec):
        return f"SFT_weight_decode[L={spec['layer']},kind={spec['stem'].split('.')[-1]}]"
    patch(cache,'matmul',annotated(cache.matmul,matmul_label))
    patch(cache,'decode',annotated(cache.decode,decode_label))
    try:yield
    finally:restore_to(0)


def field_annotations():
    for name in ('read_host','read_encoded'):
        original=getattr(roots.Roots,name)
        def label(self,state,start,names,kind=name):
            return f"SFT_{kind}[L={state.root_index},start={start},fields={','.join(names)}]"
        patch(roots.Roots,name,annotated(original,label))


def start(scope):
    global ACTIVE,PROFILER
    assert not ACTIVE and PROFILER is None and len(RESTORES)==2
    torch=scope['torch'];field_annotations()
    PROFILER=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,with_stack=False,profile_memory=False,with_flops=False)
    PROFILER.start()
    PROFILER.toggle_collection_dynamic(False,[torch.profiler.ProfilerActivity.CPU])
    ACTIVE=True


class Overlap(parent.Overlap):
    def timed(self,phase,document,start,end,operation,*args):
        global CPU_ENABLED,WINDOWS
        selected=ACTIVE and self.repetition==1 and phase=='backward' and document==2 and start in POLICY['CPU_backward_starts']
        if not selected:return super().timed(phase,document,start,end,operation,*args)
        assert not CPU_ENABLED
        import torch
        activity=[torch.profiler.ProfilerActivity.CPU]
        PROFILER.toggle_collection_dynamic(True,activity);CPU_ENABLED=True;WINDOWS+=1
        try:return super().timed(phase,document,start,end,operation,*args)
        finally:
            CPU_ENABLED=False;PROFILER.toggle_collection_dynamic(False,activity)


def stop(scope):
    global ACTIVE,PROFILER,PROOF
    assert ACTIVE and not CPU_ENABLED and WINDOWS==8 and PROFILER is not None and PROOF is None
    ACTIVE=False;PROFILER.stop();restore_to(2)
    directory=scope['output'];trace=directory/'rank3.current-kernels.json'
    PROFILER.export_chrome_trace(str(trace))
    assert 0<trace.stat().st_size<=3*2**30,'Retain oversized trace; no unchanged retry'
    table=[]
    for row in PROFILER.key_averages():
        table.append(dict(name=row.key,calls=row.count,CPU_total_us=row.cpu_time_total,
            self_CPU_us=row.self_cpu_time_total,device_total_us=row.device_time_total,
            self_device_us=row.self_device_time_total))
    table.sort(key=lambda row:row['self_device_us'],reverse=True)
    path=directory/'rank3.current-kernel-table.json'
    base.write(path,dict(policy=POLICY,operators=table,
        scope='Nested operator device times overlap; raw trace kernel/copy intervals are authoritative. No tensor shapes or inputs retained.'))
    PROOF=dict(policy=POLICY,trace=dict(path=str(trace),sha256=base.sha(trace)),
        operator_table=dict(path=str(path),sha256=base.sha(path)),
        stopped=True,field_hooks_restored=True,record_shapes_retains_inputs_disabled=True,
        CPU_annotation_windows=WINDOWS,CUDA_continuous_entire_update=True,bytes=trace.stat().st_size,
        MFU_qualified=False,performance_promotion_allowed=False)
    PROFILER=None;scope['report']['current_kernel_profile']=PROOF


def record_profile(scope):
    if scope['rank']==3 and scope['repetition']==1:stop(scope)
    parent._worker.__globals__['_record_stage_profile'](scope)
    if scope['rank']==3 and scope['repetition']==0:start(scope)


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,
    'training':SimpleNamespace(**{**vars(parent.make_execution.__globals__['training']),'Overlap':Overlap})},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,
    '_make_execution':make_execution,'_record_stage_profile':record_profile,'__doc__':__doc__},'rank_main')
_rank=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def rank_main(plan,output):
    if int(os.environ['LOCAL_RANK'])!=3:return _rank(plan,output)
    try:
        with owner_annotations():_rank(plan,output)
        assert PROOF is not None and not ACTIVE and PROFILER is None and not RESTORES
    finally:
        if PROFILER is not None:
            # Stopping CUPTI could wait on failed peer work. Keep the existing
            # process cleanup path and a small incomplete-profile receipt.
            base.write(output/'rank3.current-kernel-profile-incomplete.json',dict(
                stopped=False,owner_hooks_restored=not RESTORES,
                reason='Original failure cleanup takes precedence over profiler stop'))


@contextmanager
def legacy_mount_validation():
    original=parent.parent.diagnostics.verify_checkpoint;code=original.__code__;scope=original.__globals__
    # Historical validators keep direct references to this function. Preserve
    # that identity while auditing the mount number, then restore its code.
    strict=FunctionType(code,scope,'strict_checkpoint_before_mount_audit')
    names=('_current_profile_strict_verify','_current_profile_mount_identity')
    assert all(name not in scope for name in names)
    scope[names[0]]=strict;scope[names[1]]=checkpoint.identity
    original.__code__=_audited_checkpoint.__code__
    try:yield
    finally:
        assert original.__code__ is _audited_checkpoint.__code__
        original.__code__=code
        for name in names:del scope[name]


def _audited_checkpoint(record):
    return _current_profile_strict_verify(_current_profile_mount_identity(record))


def validate_plan(plan):
    record=plan['current_kernel_control_plan'];assert base.sha(record['path'])==record['sha256']
    previous=base.read(record['path'])
    assert plan['checkpoint_identity']==checkpoint.identity(previous['checkpoint_identity'])
    with legacy_mount_validation():parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','current_kernel_control_plan','current_kernel_profile_policy','checkpoint_identity'}
    assert set(plan)-set(previous)<=changed and all(plan.get(k)==v for k,v in previous.items() if k not in changed)
    assert plan['current_kernel_profile_policy']==POLICY and plan['cost']==previous['cost']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':parent.parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
