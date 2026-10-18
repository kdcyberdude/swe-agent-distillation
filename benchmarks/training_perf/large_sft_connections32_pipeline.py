"""Conditional actual-model32-compute/32-copy-connection control.

Keep the fitted native31 model arithmetic, topology, state export and caps.
Admission requires a reviewed actual-model trace; the headless8vs32 result
does not test resident NCCL alongside the model's many transfer streams.
"""
import argparse
import inspect
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_marlin_resident_pipeline as parent
except ImportError:
    import large_sft_marlin_resident_pipeline as parent

base=parent.base
SEAMS=[
    ("    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'\n",
     "    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='32'\n"
     "    os.environ['CUDA_DEVICE_MAX_COPY_CONNECTIONS']='32'\n"),
    ("    report['CUDA_DEVICE_MAX_CONNECTIONS']=os.environ['CUDA_DEVICE_MAX_CONNECTIONS']",
     "    report['CUDA_DEVICE_MAX_CONNECTIONS']=os.environ['CUDA_DEVICE_MAX_CONNECTIONS']\n"
     "    report['CUDA_DEVICE_MAX_COPY_CONNECTIONS']=os.environ['CUDA_DEVICE_MAX_COPY_CONNECTIONS']"),
]


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent._worker.__globals__,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_model_math_with32connections','exec'),scope)
_worker=scope['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def check_trace_review(plan):
    review=parent.reference(plan['connections_model_trace_review'])
    assert review['admit_one_connections32_model_pilot'] and not review['causal_slowdown_proven']
    assert review['unobserved_model_control_plan']==plan['connections_control_plan']
    trace=parent.reference(review['qualified_windowed_model_trace_analysis'])
    assert trace['all_sampled_native_CPU_dispatches_and_annotations_correlated']
    raw=trace['trace']
    assert raw['rank']==3 and base.sha(raw['path'])==raw['sha256']
    assert Path(raw['path']).stat().st_size==raw['bytes']<=2*2**30
    observed=parent.reference(trace['model_readout'])
    assert observed['passed'] and observed['timing_excluded_from_speed_promotion']
    assert observed['transport_kernel_traces']==[raw]
    observed_job=parent.reference(observed['records']['job'])
    path=observed_job['command'][observed_job['command'].index('--plan')+1]
    assert base.sha(path)==observed_job['source_sha256'][path]
    traced_plan=base.read(path)
    assert traced_plan['transport_trace_control_plan']==plan['connections_control_plan']


def validate_plan(plan):
    assert Path(plan['artifact_directory']).name==plan['job_label'],'Per-run artifact directory required'
    previous=parent.reference(plan['connections_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','connections_control_plan','connections_control_readout',
        'connections_model_trace_review','CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in changed),'Connection control must preserve recipe and caps'
    assert plan['CUDA_DEVICE_MAX_CONNECTIONS']==plan['CUDA_DEVICE_MAX_COPY_CONNECTIONS']==32
    control=parent.reference(plan['connections_control_readout'])
    assert control['passed'] and control['full_model_memory_admitted_for_this_short_run']
    job=parent.reference(control['records']['job']);path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['connections_control_plan']['path'] and base.sha(path)==plan['connections_control_plan']['sha256']
    check_trace_review(plan)
    assert Path(plan['queue_directory']).name==plan['job_label']
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    return {**plan,'_checkpoint_identity_verified':parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def result_source():
    original=inspect.getsource(parent.validate_results)
    before="        assert result['CUDA_DEVICE_MAX_CONNECTIONS']=='8'"
    after="        assert result['CUDA_DEVICE_MAX_CONNECTIONS']==result['CUDA_DEVICE_MAX_COPY_CONNECTIONS']=='32'"
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


result_scope={**vars(parent),'validate_plan':validate_plan}
exec(compile(result_source(),__file__+':same_original_result_guards_with32connections','exec'),result_scope)
validate_results=result_scope['validate_results']
_readout=FunctionType(parent.readout.__code__,{**parent.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_connections32_model_pilot_v1','scope':__doc__,
        'CUDA_DEVICE_MAX_CONNECTIONS':32,'CUDA_DEVICE_MAX_COPY_CONNECTIONS':32,
        'causal_slowdown_proven':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
