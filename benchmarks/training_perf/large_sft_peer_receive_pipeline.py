"""Unchanged host-relay training with independent CPU receive progress per peer."""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_peer_receive_wire as wire
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_peer_receive_wire as wire

base=parent.base
training=parent.training
initialize=parent.Overlap.__init__


class Overlap(parent.Overlap):
    __init__=FunctionType(initialize.__code__,{**initialize.__globals__,'wire':SimpleNamespace(Runtime=wire.Runtime)},'__init__')


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,
    'training':SimpleNamespace(**{**vars(training),'Overlap':Overlap})},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    assert Path(plan['artifact_directory']).name==plan['job_label'],'Per-run artifact directory required'
    previous=parent.parent.reference(plan['peer_receive_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','peer_receive_control_plan','peer_receive_control_readout',
        'peer_receive_wire_admission','peer_receive_policy'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in changed),'Peer progress must preserve recipe and caps'
    assert plan['peer_receive_policy']==wire.POLICY
    control=parent.parent.reference(plan['peer_receive_control_readout'])
    assert control['passed'] and control['all_host_relay_lifecycle_and_buffer_bounds_exact']
    job=parent.parent.reference(control['records']['job']);path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['peer_receive_control_plan']['path'] and base.sha(path)==plan['peer_receive_control_plan']['sha256']
    proof=parent.parent.reference(plan['peer_receive_wire_admission'])
    assert proof['all3840_packets_exact'] and proof['all_actual_buffers_expandable']
    assert proof['all_peer_workers_closed_and_atomic_H2D_enqueue'] and proof['compiled_program']==plan['overlap_wire_programs']
    assert proof['policy']==wire.POLICY and proof['admit_one_unprofiled_model_screen'] and not proof['MFU_qualified']
    assert proof['control_plan']==plan['peer_receive_control_plan']
    for name,digest in proof['runtime_source_sha256'].items():assert plan['source_sha256'][name]==digest
    assert Path(plan['queue_directory']).name==plan['job_label']
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    return {**plan,'_checkpoint_identity_verified':parent.parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')
_validate=FunctionType(parent._validate.__code__,{**parent._validate.__globals__,'validate_plan':validate_plan},'validate_results')
_host=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'_validate':_validate},'validate_results')


def validate_results(plan,results):
    report=_host(plan,results)
    compiled,_=parent.parent.parent.programs(plan)
    for rank,result in enumerate(results):
        stage=compiled['gpus'].index(rank)
        peers=sorted({r['peer'] for r in compiled['programs'][stage] if r['kind']=='recv'})
        expected=dict(policy=wire.POLICY,peers=peers,all_workers_closed=True,atomic_shared_H2D_enqueue=True)
        for row in result['overlap_lifetimes']:assert row['transport']['peer_receive_progress']==expected
    return {**report,'all_peer_receive_worker_counts_and_retirements_exact':True}


_readout=FunctionType(parent._readout.__code__,{**parent._readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_peer_receive_model_pilot_v1','scope':__doc__,
        'peer_receive_policy':wire.POLICY,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
