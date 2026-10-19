"""Uninstrumented overlap pilot with isolated directional one-CTA wire groups.

Keep all decoder math, storage, document sums and original world-group AVG.
The admitted packet proof establishes transport behavior, not model speed.
"""
import argparse
import inspect
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_overlap_pipeline as parent
    from . import large_sft_directional_wire as transport
except ImportError:
    import large_sft_overlap_pipeline as parent
    import large_sft_directional_wire as transport

base=parent.base
_initialize=parent.training.Overlap.__init__


class Overlap(parent.training.Overlap):
    __init__=FunctionType(_initialize.__code__,{**_initialize.__globals__,'wire':transport},'__init__')

    def close(self):
        result=super().close();self.runtime.close();return result


_training=SimpleNamespace(**{**vars(parent.training),'Overlap':Overlap})
_make=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'training':_training},'make_execution')


def make_execution(scope):
    execution=_make(scope)
    scope['report']['directional_wire_groups']=execution.runtime.dist.proof
    return execution


BEFORE="'six_document_KV_admission','receive_ahead_overlap'}"
AFTER="'six_document_KV_admission','receive_ahead_overlap','directional_wire_admission'}"


def validator_source():
    original=inspect.getsource(parent.validate_plan)
    assert original.count(BEFORE)==1;changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original
    return changed


_validation=dict(vars(parent))
exec(compile(validator_source(),__file__+':one_additional_required_transport_admission','exec'),_validation)
_parent_validate=_validation['validate_plan']


def validate_plan(plan):
    checked=_parent_validate(plan)
    reference=plan['directional_wire_admission'];assert base.sha(reference['path'])==reference['sha256']
    proof=base.read(reference['path'])
    assert proof['admitted'] and proof['all_actual_wire_buffers_expandable'] and proof['total_packet_checks']==3840
    assert proof['original_world_AVG_4096_before_after_exact_all_six_ranks'] and proof['wire_group_options_and_cleanup_verified']
    assert proof['actual_twenty_wire_communicator_inits_with_one_P2P_channel'] and proof['actual_twenty_two_rank_communicators_destroyed']
    assert proof['directional_wire_groups']==dict(phases=['F','B'],min_ctas=1,max_ctas=1,original_world_group_unchanged=True)
    for name,digest in proof['source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')
_cleanup=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__file__':__file__,'validate_plan':validate_plan,
    'rank_main':rank_main,'cleanup_ranks':_cleanup},'main')
_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'validate_plan':validate_plan},'validate_results')


def validate_results(plan,results):
    report=_validate(plan,results)
    for result in results:
        assert result['directional_wire_groups']==dict(group_order=['F','B'],min_ctas=1,max_ctas=1,wire_groups=2,
            original_world_group_preserved=True,wire_groups_closed=True)
    return {**report,'all_six_directional_groups_closed_and_original_world_preserved':True}


_readout=FunctionType(parent.readout.__code__,{**parent.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_directional_one_CTA_overlap_pilot_readout_v1','scope':__doc__,
        'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
