"""Sixteen isolated GPU0 packet traces and26 actual warm backward inputs.

Keep the best closed31-cache storage recipe and every update diagnostic. Device
joins bound the selected packet traces; all instrumented timing is excluded
from performance promotion. Shapes, stacks, memory and FLOP recording stay off.
"""
from contextlib import contextmanager
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_decode_reuse_model as parent
    from . import large_sft_fresh_GPU2_kernel_profile as helpers
except ImportError:
    import large_sft_fresh_decode_reuse_model as parent
    import large_sft_fresh_GPU2_kernel_profile as helpers
base=parent.base;reference=parent.reference;SELECTED=parent.SELECTED;RESIDENT_BYTES=parent.RESIDENT_BYTES
roots=helpers.roots;codec=helpers.codec
STEMS={f'model.language_model.layers.{index}.mlp.{kind}_proj' for index in range(9,21) for kind in ('gate','up')}|{
    f'model.language_model.layers.{index}.self_attn.q_proj' for index in (11,17)}
POLICY=dict(rank=0,repetition=1,document=2,phases=['forward','backward'],starts=list(range(24*1024,32*1024,1024)),
    record_shapes=False,with_stack=False,profile_memory=False,with_flops=False,
    CPU_and_CUDA_only_selected_packets=True,successful_packet_device_joins=True,trace_max_bytes=512*2**20)
ACTIVE={};RESTORES=[];CPU_ENABLED=False;PROFILER=None;PROOF=None;WINDOWS=[]
patch=FunctionType(helpers.patch.__code__,globals(),'patch')
restore=FunctionType(helpers.restore.__code__,globals(),'restore')
annotated=FunctionType(helpers.annotated.__code__,globals(),'annotated')


class Cache(parent.NativeCache):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.capture_open=True;self.GPU0_captured={}

    def matmul(self,torch,incoming,weight,spec):
        result=super().matmul(torch,incoming,weight,spec)
        if self.capture_open and incoming.shape[0]==1024 and spec['stem'] in STEMS and spec['stem'] not in self.GPU0_captured:
            from safetensors.torch import save_file
            row=dict(ACTIVE['report']['active_overlap_compute'])
            assert self.stats['rank']==0 and row['phase']=='B' and row['repetition']==0 and row['end']-row['start']==1024
            assert incoming.dtype==torch.bfloat16 and incoming.device.index==0
            assert bool(torch.isfinite(incoming).all()) and bool(incoming.ne(0).any())
            directory=ACTIVE['output']/'rank0.actual_VJP_inputs';directory.mkdir(exist_ok=True)
            path=directory/(spec['stem']+'.safetensors');assert not path.exists()
            save_file(dict(incoming=incoming.detach().cpu().contiguous()),str(path))
            self.GPU0_captured[spec['stem']]=dict(path=str(path),sha256=base.sha(path),descriptor=spec,shape=list(incoming.shape),
                source_stride=list(incoming.stride()),actual_compute=row,represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False)
        return result


def cache_factory(owner,layers,cap_bytes,rank):
    return Cache(owner,layers,cap_bytes,rank) if rank==0 else parent.cache_factory(owner,layers,cap_bytes,rank)


original=parent.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':cache_factory},
    original.__name__,original.__defaults__,original.__closure__))
original=parent.weights.__wrapped__
weights=contextmanager(FunctionType(original.__code__,{**original.__globals__,'native_binding':native_binding},
    original.__name__,original.__defaults__,original.__closure__))
annotations=contextmanager(FunctionType(helpers.annotations.__wrapped__.__code__,{**helpers.annotations.__wrapped__.__globals__,
    'parent':SimpleNamespace(pilot=SimpleNamespace(Cache=Cache)),'RESTORES':RESTORES,'patch':patch,'restore':restore,'annotated':annotated},'annotations'))


def activities(torch):return [torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]


def start(scope):
    global PROFILER
    assert PROFILER is None and PROOF is None and not WINDOWS and not CPU_ENABLED
    torch=scope['torch'];assert torch.__version__=='2.13.0+cu130' and torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
    PROFILER=torch.profiler.profile(activities=activities(torch),record_shapes=False,with_stack=False,profile_memory=False,with_flops=False)
    PROFILER.start();PROFILER.toggle_collection_dynamic(False,activities(torch))


def selected(repetition,phase,document,start):
    return repetition==1 and phase in POLICY['phases'] and document==2 and start in POLICY['starts']


def timed(original,execution,phase,document,start,end,operation,*args):
    global CPU_ENABLED
    if PROFILER is None or not selected(execution.repetition,phase,document,start):return original(phase,document,start,end,operation,*args)
    assert not CPU_ENABLED
    import torch
    torch.cuda.synchronize(0);PROFILER.toggle_collection_dynamic(True,activities(torch));CPU_ENABLED=True
    try:
        with torch.profiler.record_function(f'SFT_packet[phase={phase},document={document},start={start}]'):
            result=original(phase,document,start,end,operation,*args)
        # No added device join on the original-operation failure path.
        torch.cuda.synchronize(0);WINDOWS.append(dict(phase=phase,document=document,start=start,end=end))
        return result
    finally:CPU_ENABLED=False;PROFILER.toggle_collection_dynamic(False,activities(torch))


def make_execution(scope):
    ACTIVE['report']=scope['report'];execution=parent.make_execution(scope)
    if scope['rank']==0:
        original=execution.timed
        hook=lambda phase,document,start,end,operation,*args:timed(original,execution,phase,document,start,end,operation,*args)
        execution.timed=hook;native_close=execution.close
        def close():
            assert execution.timed is hook
            execution.timed=original
            return native_close()
        execution.close=close
    return execution


def stop(scope):
    global PROFILER,PROOF
    assert PROFILER is not None and len(WINDOWS)==16 and not CPU_ENABLED and PROOF is None
    assert {(row['phase'],row['start']) for row in WINDOWS}=={(phase,start) for phase in POLICY['phases'] for start in POLICY['starts']}
    PROFILER.stop();directory=scope['output'];trace=directory/'rank0.packet-kernels.json';PROFILER.export_chrome_trace(str(trace))
    assert 0<trace.stat().st_size<=POLICY['trace_max_bytes'],'Retain oversized trace; no unchanged retry'
    table=[dict(name=row.key,calls=row.count,CPU_total_us=row.cpu_time_total,self_CPU_us=row.self_cpu_time_total,
        device_total_us=row.device_time_total,self_device_us=row.self_device_time_total) for row in PROFILER.key_averages()]
    table.sort(key=lambda row:row['self_device_us'],reverse=True);path=directory/'rank0.packet-kernel-table.json'
    base.write(path,dict(policy=POLICY,operators=table,scope='Sixteen joined packet samples, not an update activity budget. Nested times overlap.'))
    PROOF=dict(policy=POLICY,stopped=True,packet_windows=list(WINDOWS),trace=dict(path=str(trace),sha256=base.sha(trace)),
        operator_table=dict(path=str(path),sha256=base.sha(path)),bytes=trace.stat().st_size,MFU_qualified=False,performance_promotion_allowed=False)
    PROFILER=None;scope['report']['GPU0_packet_kernel_profile']=PROOF


def record_profile(scope):
    if scope['rank']==0 and scope['repetition']==1:stop(scope)
    parent.worker.__globals__['_record_stage_profile'](scope)
    if scope['rank']==0:
        cache=scope['weight_cache']
        if scope['repetition']==0:
            assert cache.capture_open and set(cache.GPU0_captured)==STEMS
            cache.capture_open=False
            scope['report']['actual_GPU0_VJP_inputs']=dict(cases=list(cache.GPU0_captured.values()),reset_warmup_only=True,measured_update_capture=False,frozen_weights_exported=False)
            start(scope)
        else:assert not cache.capture_open


worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,'_record_stage_profile':record_profile,'_resident':SimpleNamespace(binding=weights)},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
outer=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')


def rank_main(plan,output):
    assert not ACTIVE;ACTIVE['output']=output
    try:
        if int(os.environ['LOCAL_RANK'])==0:
            with annotations():outer(plan,output)
            assert PROOF is not None and PROFILER is None and not RESTORES
        else:outer(plan,output)
    finally:
        if PROFILER is not None:base.write(Path(output)/'rank0.packet-profile-incomplete.json',dict(stopped=False,hooks_restored=not RESTORES,
            reason='Preserve original failed-peer cleanup; do not block on profiler stop'))
        ACTIVE.clear()


METADATA={'GPU0_profile_control_plan','GPU0_profile_control_readout','GPU0_partial_profile_policy','capture_actual_GPU0_VJP_incomings'}


def validate_plan(plan):
    previous=reference(plan['GPU0_profile_control_plan']);parent.validate_plan(previous)
    allowed=parent.parent.parent.IDENTITY|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Profiler/capture must preserve recipe, all diagnostics and every original cap'
    assert plan['GPU0_partial_profile_policy']==POLICY and plan['capture_actual_GPU0_VJP_incomings'] is True
    control=reference(plan['GPU0_profile_control_readout']);assert control['passed'] and control['all18_owned_gradient_words_exact'] and control['all880_endpoint_words_exact']
    checked=parent.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
