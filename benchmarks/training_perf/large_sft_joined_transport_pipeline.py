"""Native31 model control with every P2P request joined before subsequent compute.

Test the net cost of removing NCCL/current-stream compute overlap, including
additional pipeline waits. Preserve model math, data, caches and update order.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_marlin_resident_pipeline as parent
    from . import large_sft_joined_wire as wire
except ImportError:
    import large_sft_marlin_resident_pipeline as parent
    import large_sft_joined_wire as wire

base=parent.base
training=parent.parent.training
initialize=training.Overlap.__init__


class Overlap(training.Overlap):
    __init__=FunctionType(initialize.__code__,{**initialize.__globals__,'wire':SimpleNamespace(Runtime=wire.Runtime)},'__init__')


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,
    'training':SimpleNamespace(**{**vars(training),'Overlap':Overlap})},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,
    '_make_execution':make_execution,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    assert Path(plan['artifact_directory']).name==plan['job_label'],'Per-run artifact directory required'
    previous=parent.reference(plan['joined_transport_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','joined_transport_control_plan','joined_transport_control_readout',
        'joined_transport_review','joined_wire_admission','communication_join_policy'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in changed),'Joined transport must preserve recipe and caps'
    assert plan['communication_join_policy']==wire.POLICY
    control=parent.reference(plan['joined_transport_control_readout'])
    assert control['passed'] and control['full_model_memory_admitted_for_this_short_run']
    job=parent.reference(control['records']['job']);path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['joined_transport_control_plan']['path'] and base.sha(path)==plan['joined_transport_control_plan']['sha256']
    review=parent.reference(plan['joined_transport_review'])
    assert review['admit_one_joined_transport_model_pilot'] and not review['causal_slowdown_proven']
    assert review['unobserved_model_control_plan']==plan['joined_transport_control_plan']
    trace=parent.reference(review['qualified_windowed_model_trace_analysis'])
    assert trace['all_sampled_native_CPU_dispatches_and_annotations_correlated']
    proof=parent.reference(plan['joined_wire_admission'])
    assert proof['all_six_ranks_two_pass_all_packet_bits_exact'] and proof['all_actual_buffers_expandable']
    assert proof['communication_join_policy']==wire.POLICY and proof['all_immediate_request_stream_join_counts_exact']
    assert proof['compiled_program']==plan['overlap_wire_programs']
    for path,digest in proof['runtime_source_sha256'].items():assert plan['source_sha256'][path]==digest
    assert Path(plan['queue_directory']).name==plan['job_label']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')
_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'validate_plan':validate_plan},'validate_results')


def validate_results(plan,results):
    report=_validate(plan,results)
    for result in results:
        for row in result['overlap_lifetimes']:
            proof=row['transport']
            assert proof['communication_join_policy']==wire.POLICY
            assert proof['immediate_request_stream_joins']*proof['passes']==proof['sends']+proof['receives']
    return {**report,'all_immediate_request_stream_join_counts_exact':True}


_readout=FunctionType(parent.readout.__code__,{**parent.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_joined_transport_model_pilot_v1','scope':__doc__,
        'communication_join_policy':wire.POLICY,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
