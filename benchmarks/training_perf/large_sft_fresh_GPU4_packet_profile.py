"""Sixteen joined GPU4 packet traces from the unchanged33-cache control."""
from contextlib import contextmanager
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_cache33_model as parent
    from . import large_sft_fresh_GPU0_packet_profile as observer
except ImportError:
    import large_sft_fresh_cache33_model as parent
    import large_sft_fresh_GPU0_packet_profile as observer
base=parent.base;reference=parent.reference;GPU_MLP=parent.GPU_MLP;ADDED=parent.ADDED
SELECTED=parent.SELECTED;RESIDENT_BYTES=parent.RESIDENT_BYTES
roots=observer.roots;codec=observer.codec
POLICY={**observer.POLICY,'rank':4}
PROFILER=None;CPU_ENABLED=False;WINDOWS=[];PROOF=None;RESTORES=[]
patch=FunctionType(observer.patch.__code__,globals(),'patch')
restore=FunctionType(observer.restore.__code__,globals(),'restore')
annotated=FunctionType(observer.annotated.__code__,globals(),'annotated')
activities=observer.activities
start=FunctionType(observer.start.__code__,globals(),'start')
selected=FunctionType(observer.selected.__code__,globals(),'selected')
annotations=contextmanager(FunctionType(observer.helpers.annotations.__wrapped__.__code__,
    {**observer.helpers.annotations.__wrapped__.__globals__,'parent':SimpleNamespace(pilot=SimpleNamespace(Cache=parent.parent.NativeCache)),
     'RESTORES':RESTORES,'patch':patch,'restore':restore,'annotated':annotated},'annotations'))


def timed(original,execution,phase,document,start,end,operation,*args):
    global CPU_ENABLED
    if PROFILER is None or not selected(execution.repetition,phase,document,start):return original(phase,document,start,end,operation,*args)
    assert not CPU_ENABLED
    import torch
    torch.cuda.synchronize(4);PROFILER.toggle_collection_dynamic(True,activities(torch));CPU_ENABLED=True
    try:
        with torch.profiler.record_function(f'SFT_packet[phase={phase},document={document},start={start}]'):
            result=original(phase,document,start,end,operation,*args)
        torch.cuda.synchronize(4);WINDOWS.append(dict(phase=phase,document=document,start=start,end=end))
        return result
    finally:CPU_ENABLED=False;PROFILER.toggle_collection_dynamic(False,activities(torch))


def make_execution(scope):
    execution=parent.make_execution(scope)
    if scope['rank']==4:
        original=execution.timed;native_close=execution.close
        hook=lambda phase,document,start,end,operation,*args:timed(original,execution,phase,document,start,end,operation,*args)
        execution.timed=hook
        def close():
            assert execution.timed is hook;execution.timed=original
            return native_close()
        execution.close=close
    return execution


def stop(scope):
    global PROFILER,PROOF
    assert PROFILER is not None and len(WINDOWS)==16 and not CPU_ENABLED and PROOF is None
    assert {(row['phase'],row['start']) for row in WINDOWS}=={(phase,start) for phase in POLICY['phases'] for start in POLICY['starts']}
    PROFILER.stop();directory=scope['output'];trace=directory/'rank4.packet-kernels.json';PROFILER.export_chrome_trace(str(trace))
    assert 0<trace.stat().st_size<=POLICY['trace_max_bytes']
    table=[dict(name=row.key,calls=row.count,CPU_total_us=row.cpu_time_total,self_CPU_us=row.self_cpu_time_total,
        device_total_us=row.device_time_total,self_device_us=row.self_device_time_total) for row in PROFILER.key_averages()]
    table.sort(key=lambda row:row['self_device_us'],reverse=True);path=directory/'rank4.packet-kernel-table.json'
    base.write(path,dict(policy=POLICY,operators=table,scope='Joined late-packet diagnostic; nested times overlap. No whole-update budget.'))
    PROOF=dict(policy=POLICY,stopped=True,packet_windows=list(WINDOWS),trace=dict(path=str(trace),sha256=base.sha(trace)),
        operator_table=dict(path=str(path),sha256=base.sha(path)),bytes=trace.stat().st_size,MFU_qualified=False,performance_promotion_allowed=False)
    PROFILER=None;scope['report']['GPU4_packet_kernel_profile']=PROOF


def record_profile(scope):
    if scope['rank']==4 and scope['repetition']==1:stop(scope)
    parent.worker.__globals__['_record_stage_profile'](scope)
    if scope['rank']==4 and scope['repetition']==0:start(scope)


worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,'_record_stage_profile':record_profile},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
outer=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')


def rank_main(plan,output):
    if int(os.environ['LOCAL_RANK'])!=4:return outer(plan,output)
    try:
        with annotations():outer(plan,output)
        assert PROOF is not None and PROFILER is None and not RESTORES
    finally:
        if PROFILER is not None:base.write(Path(output)/'rank4.packet-profile-incomplete.json',dict(stopped=False,hooks_restored=not RESTORES,
            reason='Preserve original failed-peer cleanup; do not block on profiler stop'))


METADATA={'GPU4_profile_control_plan','GPU4_profile_control_readout','GPU4_partial_profile_policy'}
IDENTITY={'schema','job_label','plan_path','queue_directory','artifact_directory','source_sha256','decision'}


def validate_plan(plan):
    previous=reference(plan['GPU4_profile_control_plan']);checked=parent.validate_plan(previous)
    assert set(plan)-set(previous)<=IDENTITY|METADATA
    assert all(plan.get(key)==value for key,value in previous.items() if key not in IDENTITY|METADATA),'Preserve all training, storage and diagnostic contracts'
    assert plan['GPU4_partial_profile_policy']==POLICY
    control=reference(plan['GPU4_profile_control_readout'])
    assert control['passed'] and control['all18_owned_gradient_words_exact'] and control['all880_endpoint_words_exact']
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')
if __name__=='__main__':main()
