"""Single-GPU3 model trace with CPU collection limited to eight backward packets."""
from contextlib import nullcontext
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_resident_transport_profile as parent
    from . import large_sft_prepared_transport_capture as bounded
except ImportError:
    import large_sft_resident_transport_profile as parent
    import large_sft_prepared_transport_capture as bounded

base=parent.base
CARDS=(3,)
DOCUMENT=2
STARTS=tuple(range(24*1024,32*1024,1024))
training=parent.parent.parent.training


class Overlap(training.Overlap):
    def timed(self,phase,document,start,end,operation,*args):
        capture=getattr(self,'bounded_capture',None)
        selected=capture is not None and self.repetition==1 and phase=='backward' and document==DOCUMENT and start in STARTS
        context=capture.CPU_window() if selected else nullcontext()
        with context:return super().timed(phase,document,start,end,operation,*args)


def begin(scope):
    if scope['rank']==3 and scope['repetition']==1:
        from vllm.model_executor.layers.quantization.utils import marlin_utils
        scope={**scope,'marlin':marlin_utils,
            'prepared_projection_groups':bounded.prepared_groups(scope['policy'],scope['weight_cache'])}
        capture=bounded.Capture(scope);scope['execution'].bounded_capture=capture;return capture
    return None


def retain_failure(scope):
    capture=scope.get('_transport_profile')
    if capture is not None and not capture.restored:
        if capture.marlin.apply_gptq_marlin_linear is capture.observed_apply and capture.native._native_forward is capture.original:
            capture.restore()
    parent.retain_failure(scope)


_training=SimpleNamespace(**{**vars(training),'Overlap':Overlap})
make_execution=FunctionType(parent.parent.make_execution.__code__,
    {**parent.parent.make_execution.__globals__,'training':_training},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,
    '_make_execution':make_execution,'_trace_begin':begin,'_retain_failure_snapshot':retain_failure,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_capture_proof(record):
    proof=parent.parent.reference(record);tested=proof['tested_capture_source']
    assert Path(tested['path']).resolve()==Path(bounded.__file__).resolve(),'Capture proof tested another implementation'
    assert tested['sha256']==base.sha(bounded.__file__)
    assert proof['admitted_for_bounded_CPU_window_model_profile']
    assert proof['all14_native_outputs_exact'] and proof['all8_tagged_dispatches_and6_outside_window_kernels_accounted']
    assert proof['actual_shared_apply_boundary_qualified']
    return proof


def validate_plan(plan):
    previous=parent.parent.reference(plan['transport_trace_control_plan']);parent.parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','transport_trace_control_plan','transport_trace_control_readout',
        'transport_trace_physical_GPUs','transport_trace_repetition','transport_trace_max_bytes_per_GPU',
        'bounded_capture_admission','CPU_annotation_document','CPU_backward_packet_starts'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in changed),'Windowed trace must preserve recipe/caps/cost'
    assert plan['transport_trace_physical_GPUs']==[3] and plan['transport_trace_repetition']==1
    assert plan['transport_trace_max_bytes_per_GPU']==parent.TRACE_LIMIT
    assert plan['CPU_annotation_document']==DOCUMENT and plan['CPU_backward_packet_starts']==list(STARTS)
    proof=parent.parent.reference(plan['transport_trace_control_readout'])
    assert proof['passed'] and proof['full_model_memory_admitted_for_this_short_run']
    job=parent.parent.reference(proof['records']['job']);path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['transport_trace_control_plan']['path'] and base.sha(path)==plan['transport_trace_control_plan']['sha256']
    admission=validate_capture_proof(plan['bounded_capture_admission'])
    for name,digest in admission['runtime_source_sha256'].items():assert plan['source_sha256'][name]==digest
    assert Path(plan['queue_directory']).name==plan['job_label']
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    return {**plan,'_checkpoint_identity_verified':parent.parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def validate_results(plan,results):
    validate=FunctionType(parent.validate_results.__code__,{**vars(parent),'validate_plan':validate_plan,'CARDS':CARDS},'validate_results')
    report=validate(plan,results);trace=results[3]['transport_kernel_trace']
    assert trace['bounded_CPU_annotations'] and trace['CUDA_continuous_for_entire_capture']
    assert trace['CPU_annotation_windows']==8 and trace['native_calls_outside_CPU_windows']>0
    assert trace['actual_apply_hook_restored'] and trace['native_forward_unmodified']
    return {**report,'CPU_annotation_document':DOCUMENT,'CPU_backward_packet_starts':list(STARTS),
        'shape_qualification_scope':'Only native calls inside eight CPU-annotated backward packets. CUDA outside the CPU window supplies NCCL/other-kernel activity, not full-update shape qualification.'}


_readout=FunctionType(parent._readout.__code__,{**parent._readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_single_GPU_windowed_transport_profile_v1','scope':__doc__,
        'timing_qualified':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in parent.sys.argv:
        parser=parent.argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
