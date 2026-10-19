"""Native31 two-update control with later receive posting and unchanged math."""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_marlin_resident_pipeline as parent
    from . import large_sft_deferred_wire as wire
except ImportError:
    import large_sft_marlin_resident_pipeline as parent
    import large_sft_deferred_wire as wire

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
    previous=parent.reference(plan['deferred_transport_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','deferred_transport_control_plan','deferred_transport_control_readout',
        'receive_deferral_policy','receive_deferral_review','receive_deferral_CPU_proof','deferred_wire_admission'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in changed),'Deferred transport must preserve recipe and caps'
    assert plan['receive_deferral_policy']==wire.POLICY
    control=parent.reference(plan['deferred_transport_control_readout'])
    assert control['passed'] and control['full_model_memory_admitted_for_this_short_run']
    job=parent.reference(control['records']['job']);path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['deferred_transport_control_plan']['path'] and base.sha(path)==plan['deferred_transport_control_plan']['sha256']
    review=parent.reference(plan['receive_deferral_review'])
    assert review['admit_one_packet_canary'] and not review['causal_speedup_proven']
    assert review['unobserved_model_control_plan']==plan['deferred_transport_control_plan']
    compiled,_=parent.parent.programs(plan);_,expected=wire.defer(compiled)
    proof=parent.reference(plan['receive_deferral_CPU_proof'])
    assert proof['compiled_program']==plan['overlap_wire_programs'] and proof['proof']==expected
    admission=parent.reference(plan['deferred_wire_admission'])
    assert admission['all_six_ranks_two_pass_all_packet_bits_exact'] and admission['all_actual_buffers_expandable']
    assert admission['compiled_program']==plan['overlap_wire_programs']
    assert admission['receive_deferral']==expected and admission['CPU_proof']==plan['receive_deferral_CPU_proof']
    for path,digest in admission['runtime_source_sha256'].items():assert plan['source_sha256'][path]==digest
    assert Path(plan['queue_directory']).name==plan['job_label']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')
_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'validate_plan':validate_plan},'validate_results')


def validate_results(plan,results):
    report=_validate(plan,results)
    compiled,_=parent.parent.programs(plan);_,expected=wire.defer(compiled)
    for result in results:
        for row in result['overlap_lifetimes']:assert row['transport']['receive_deferral']==expected
    return {**report,'all_receive_deferral_program_proofs_exact':True}


_readout=FunctionType(parent.readout.__code__,{**parent.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_deferred_receive_model_pilot_v1','scope':__doc__,
        'receive_deferral_policy':wire.POLICY,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
