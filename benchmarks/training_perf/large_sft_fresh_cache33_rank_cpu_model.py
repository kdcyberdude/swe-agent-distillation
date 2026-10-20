"""Exact33-cache pilot with three physical, L3-local CPU cores per rank."""
import os
from pathlib import Path
from types import FunctionType
try:
    from . import large_sft_fresh_cache33_model as parent
except ImportError:
    import large_sft_fresh_cache33_model as parent
base=parent.base;reference=parent.reference;GPU_MLP=parent.GPU_MLP;ADDED=parent.ADDED
SELECTED=parent.SELECTED;RESIDENT_BYTES=parent.RESIDENT_BYTES
RANK_CPUs=[[0,1,2],[3,4,5],[6,8,9],[12,13,14],[15,16,17],[18,19,20]]
METADATA={'rank_cpu_control_plan','rank_cpu_control_readout','rank_cpu_topology'}
IDENTITY={'schema','job_label','plan_path','artifact_directory','queue_directory','source_sha256','decision'}


def topology():
    result={}
    for cpu in {*range(26),31}:
        root=Path(f'/sys/devices/system/cpu/cpu{cpu}')
        result[str(cpu)]={name:(root/'topology'/name).read_text().strip() for name in ('physical_package_id','core_id','thread_siblings_list')}
        result[str(cpu)]['L3_shared_cpu_list']=(root/'cache/index3/shared_cpu_list').read_text().strip()
    return result


def validate_topology(proof):
    assert proof['rank_CPUs']==RANK_CPUs and proof['topology']==topology(),'CPU topology changed'
    physical=lambda cpu:tuple(proof['topology'][str(cpu)][key] for key in ('physical_package_id','core_id'))
    selected={physical(cpu) for group in RANK_CPUs for cpu in group};assert len(selected)==18 and physical(31) not in selected
    assert all(len({proof['topology'][str(cpu)]['L3_shared_cpu_list'] for cpu in group})==1 for group in RANK_CPUs)


def validate_plan(plan):
    previous=reference(plan['rank_cpu_control_plan']);checked=parent.validate_plan(previous)
    assert set(plan)-set(previous)<=METADATA|IDENTITY
    assert all(plan.get(key)==value for key,value in previous.items() if key not in METADATA|IDENTITY),'Only rank CPU placement and its provenance may change'
    control=reference(plan['rank_cpu_control_readout'])
    assert control['passed'] and control['all18_owned_gradient_words_exact'] and control['all880_endpoint_words_exact'] and control['total_cache_sites']==33
    validate_topology(reference(plan['rank_cpu_topology']))
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


def threads():
    result={}
    for path in Path('/proc/self/task').iterdir():
        try:result[path.name]=sorted(os.sched_getaffinity(int(path.name)))
        except ProcessLookupError:pass
    return result


original_profile=parent.worker.__globals__['_record_stage_profile']


def profile(scope):
    original_profile(scope);rank=scope['rank'];actual=threads();expected=set(RANK_CPUs[rank])
    assert actual and all(set(cores)<=expected for cores in actual.values()),'A worker thread escaped the declared CPU placement'
    scope['report'].setdefault('rank_cpu_affinity_history',[]).append(dict(repetition=scope['repetition'],rank=rank,threads=actual))


worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_record_stage_profile':profile},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
native_rank=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')


def rank_main(plan,output):
    rank=int(os.environ['LOCAL_RANK']);before=threads();requested=set(RANK_CPUs[rank])
    assert requested<=set(os.sched_getaffinity(0)),'Rank placement is outside the queue trainer affinity'
    for tid in before:
        try:os.sched_setaffinity(int(tid),requested)
        except ProcessLookupError:pass
    native_rank(plan,output)
    path=output/f'rank{rank}.result.json';result=base.read(path)
    result['rank_cpu_affinity_binding']=dict(rank=rank,requested=sorted(requested),initial_thread_affinities=before,only_this_process_threads_changed=True)
    base.write(path,result)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')
if __name__=='__main__':main()
