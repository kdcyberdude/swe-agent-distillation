"""Canonical native-pack forward reuse under the explicit quality protocol.

Require the closed prospective baseline and both canonical decoder proofs.
Keep their original numerical evidence separate from native trajectories,
held-out quality and sustained performance qualification.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_qualified_trajectory_pipeline as parent
    from . import large_sft_global_native_pack_pipeline as packed
except ImportError:
    import large_sft_qualified_trajectory_pipeline as parent
    import large_sft_global_native_pack_pipeline as packed

base=parent.base


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    assert plan['global_native_probability_parts_forward'] is True
    admission=plan['native_pack_decoder_admission'];baseline=plan['prospective_pipeline_pilot_acceptance']
    assert base.sha(admission['path'])==admission['sha256'] and base.sha(baseline['path'])==baseline['sha256']
    decoder=base.read(admission['path']);control=base.read(baseline['path'])
    assert decoder['admitted'] and decoder['all2_canonical_native_pack_decoder_jobs_closed']
    assert decoder['checkpoint_layer_scalar_sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    for name,digest in decoder['source_sha256'].items():assert plan['source_sha256'][name]==digest
    assert control['passed'] and control['canonical_checkpoint_scale_rank_proofs']==6
    assert control['all3_actual_updates_finite_and_identical_across_ranks']
    assert control['schema']=='large_sft_prospective_quality_protocol_pipeline_pilot_readout_v1'
    assert control['records']['job']==plan['baseline_pipeline_job']
    return checked


rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'layers':packed._layers},'rank_main')
_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.launch.normalized_main(_main,__file__)


def validate_results(plan,results):
    validate_plan(plan)
    report=parent.validate_results(plan,results);checked=0
    for result in results:
        _,first,last=next(row for row in plan['token_stages'] if row[0]==result['rank'])
        expected=[index for index in range(first,last) if index%6==5]
        for row in result['rows']:
            for document in row['documents']:
                assert document['execution']['global_native_probability_parts_layers']==expected
                checked+=len(expected)
    assert checked==180
    return {**report,'native_global_forward_dispatch_scopes_checked':checked}


def readout(directory):
    function=FunctionType(parent.parent.losses.readout.__code__,{**vars(parent.parent.losses),
        'validate_results':validate_results},'readout')
    report=function(directory)
    report.update(schema='large_sft_prospective_quality_native_pack_pipeline_pilot_readout_v1',scope=__doc__,
        training_quality_qualified=False,numerical_qualified=False,sustained600s_qualified=False)
    return report


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
