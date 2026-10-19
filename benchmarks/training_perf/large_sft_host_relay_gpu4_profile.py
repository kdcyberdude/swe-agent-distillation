"""GPU4 activity and CPU transport waits in the unchanged winning host relay.

CUDA is continuous for the first steady update. CPU native shape labels cover
eight backward packets only. Profiler timings cannot promote speed or quality.
"""
import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_host_relay_wait_profile as waits
    from . import large_sft_windowed_transport_profile as window
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_host_relay_wait_profile as waits
    import large_sft_windowed_transport_profile as window

base=parent.base
resident=window.parent
TRACE_LIMIT=3*2**30
CARDS=(4,)
training=parent.training
initialize=parent.Overlap.__init__


class Overlap(parent.Overlap):
    __init__=FunctionType(initialize.__code__,{**initialize.__globals__,'wire':SimpleNamespace(Runtime=waits.runtime)},'__init__')

    def timed(self,phase,document,start,end,operation,*args):
        capture=getattr(self,'bounded_capture',None)
        selected=capture is not None and self.repetition==1 and phase=='backward' and document==window.DOCUMENT and start in window.STARTS
        with capture.CPU_window() if selected else nullcontext():
            return super().timed(phase,document,start,end,operation,*args)


_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,
    'training':SimpleNamespace(**{**vars(training),'Overlap':Overlap})},'make_execution')


def make_execution(scope):
    execution=_execution(scope)
    if scope['rank']==4:scope['report']['host_relay_request_waits']=execution.runtime.wait_samples
    return execution


def begin_source():
    import inspect
    original=inspect.getsource(window.begin)
    assert original.count("scope['rank']==3")==1
    return original.replace("scope['rank']==3","scope['rank']==4",1)


begin_scope={**window.begin.__globals__}
exec(compile(begin_source(),__file__+':same_shared_apply_capture_GPU4','exec'),begin_scope)
begin=begin_scope['begin']


def source():
    assert parent._worker.__code__ is parent.parent._worker.__code__
    original=parent.parent.source();assert original.count(resident.BEFORE)==1
    return original.replace(resident.BEFORE,resident.AFTER,1)


scope={**parent._worker.__globals__,'_make_execution':make_execution,'_trace_begin':begin,
    '_record_stage_profile':resident.record_profile,'_retain_failure_snapshot':window.retain_failure,'__doc__':__doc__}
exec(compile(source(),__file__+':same_host_relay_training_with_GPU4_trace','exec'),scope)
_worker=scope['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    assert Path(plan['artifact_directory']).name==plan['job_label'],'Per-run trace directory required'
    previous=parent.parent.reference(plan['transport_trace_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','transport_trace_control_plan','transport_trace_control_readout',
        'transport_trace_physical_GPUs','transport_trace_repetition','transport_trace_max_bytes_per_GPU',
        'bounded_capture_admission','CPU_annotation_document','CPU_backward_packet_starts','host_relay_CPU_wait_observation'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in changed),'Host-relay profile must preserve recipe/caps/cost'
    assert plan['transport_trace_physical_GPUs']==[4] and plan['transport_trace_repetition']==1
    assert plan['transport_trace_max_bytes_per_GPU']==TRACE_LIMIT and plan['host_relay_CPU_wait_observation'] is True
    assert plan['CPU_annotation_document']==window.DOCUMENT and plan['CPU_backward_packet_starts']==list(window.STARTS)
    proof=parent.parent.reference(plan['transport_trace_control_readout'])
    assert proof['passed'] and proof['all_host_relay_lifecycle_and_buffer_bounds_exact']
    job=parent.parent.reference(proof['records']['job']);path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['transport_trace_control_plan']['path'] and base.sha(path)==plan['transport_trace_control_plan']['sha256']
    capture=window.validate_capture_proof(plan['bounded_capture_admission'])
    assert capture['physical_gpu']==4,'Capture proof must cover actualGPU4'
    for name,digest in capture['runtime_source_sha256'].items():assert plan['source_sha256'][name]==digest
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    return {**plan,'_checkpoint_identity_verified':parent.parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
_main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def main():
    previous=resident.TRACE_LIMIT;resident.TRACE_LIMIT=TRACE_LIMIT
    try:return _main()
    finally:resident.TRACE_LIMIT=previous


_audit=FunctionType(parent._validate.__code__,{**parent._validate.__globals__,'validate_plan':validate_plan},'validate_results')
_host=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'_validate':_audit},'validate_results')
_traces=FunctionType(resident.validate_results.__code__,{**vars(resident),
    'parent':SimpleNamespace(**{**vars(parent),'validate_results':_host,'_validate':_audit}),
    'validate_plan':validate_plan,'CARDS':CARDS,'TRACE_LIMIT':TRACE_LIMIT},'validate_results')


def validate_results(plan,results):
    report=_traces(plan,results);trace=results[4]['transport_kernel_trace']
    assert trace['CPU_annotation_windows']==8 and trace['bounded_CPU_annotations'] and trace['CUDA_continuous_for_entire_capture']
    assert trace['native_calls_outside_CPU_windows']>0 and trace['actual_apply_hook_restored'] and trace['native_forward_unmodified']
    assert trace['prepared_projection_groups']==28
    assert all('host_relay_request_waits' not in r for rank,r in enumerate(results) if rank!=4)
    compiled,_=parent.parent.parent.programs(plan);stage=compiled['gpus'].index(4)
    expected={(receive,row['message'],row['peer'],row['start'],row['end'],
        compiled['messages'][row['message']]['phase'],compiled['messages'][row['message']]['document'])
        for receive,kind in ((True,'recv'),(False,'send')) for row in compiled['programs'][stage] if row['kind']==kind}
    rows=results[4]['host_relay_request_waits'];assert len(rows)==3*len(expected)==2304
    for repetition in (0,1,2):
        selected=[r for r in rows if r['repetition']==repetition]
        assert len(selected)==len(expected)
        assert {(r['receive'],r['message'],r['peer'],r['start'],r['end'],r['phase'],r['document']) for r in selected}==expected
        assert all(math.isfinite(r['CPU_start_monotonic_seconds']) and math.isfinite(r['CPU_stop_monotonic_seconds'])
            and 0<r['CPU_start_monotonic_seconds']<r['CPU_stop_monotonic_seconds'] for r in selected)
        assert all(a['CPU_stop_monotonic_seconds']<=b['CPU_start_monotonic_seconds'] for a,b in zip(selected,selected[1:]))
    return {**report,'all2304_GPU4_CPU_request_wait_identities_and_bounds_exact':True,
        'CPU_annotation_document':window.DOCUMENT,'CPU_backward_packet_starts':list(window.STARTS)}


_readout=FunctionType(parent._readout.__code__,{**parent._readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_host_relay_GPU4_profile_v1','scope':__doc__,
        'transport_trace_artifact_budget_bytes':TRACE_LIMIT,'timing_excluded_from_speed_promotion':True,
        'timing_qualified':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
