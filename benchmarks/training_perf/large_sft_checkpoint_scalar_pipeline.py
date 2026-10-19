"""Native-checkpoint pipeline entrypoint with all60 frozen scales verified.

Restore checkpoint-first scalar materialization; keep the original model
formulas, caches, head, gradient route, optimizer and fixed acceptance gates.
Require six fresh canonical decoder proofs; unit-scale controls cannot admit
this corrected model. Preserve the queue-pinned plan path through its symlink.
"""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_checkpoint_scalars as canonical
    from . import large_sft_token_pipeline_diagnostics as original
    from . import large_sft_token_pipeline_launch_v2 as launch
    from . import large_sft_token_pipeline_loss_readout as losses
except ImportError:
    import large_sft_checkpoint_scalars as canonical
    import large_sft_token_pipeline_diagnostics as original
    import large_sft_token_pipeline_launch_v2 as launch
    import large_sft_token_pipeline_loss_readout as losses


def source():
    return original.parent.layers.stage.fast.local.attention.replace(original.source(),[
        ('        materialize(torch,policy,native,old,rank,stage_index)',
         "        report['checkpoint_layer_scalars']=materialize(torch,policy,native,old,rank,stage_index)",1),
    ])


def validate_plan(plan):
    checked=original.validate_plan(plan)
    assert plan['canonical_checkpoint_layer_scalars'] is True
    record=plan['canonical_decoder_admission'];assert record and record.get('sha256')
    assert original.base.sha(record['path'])==record['sha256']
    evidence=original.base.read(record['path'])
    assert evidence['admitted'] and evidence['all6_canonical_decoder_jobs_closed']
    assert evidence['checkpoint_layer_scalar_sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    for name,digest in evidence['source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_scope={**original.rank_main.__globals__,'materialize':canonical.materialize}
exec(compile(source(),__file__+':checkpoint_scales_and_existing_diagnostics','exec'),_scope)
rank_main=_scope['rank_main']
_main=FunctionType(original.main.__code__,{**original.main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=launch.normalized_main(_main,__file__)


def validate_results(plan,results):
    report=losses.validate_results(plan,results)
    for rank in results:
        proof=rank['checkpoint_layer_scalars']
        assert proof['layers']==60 and proof['all_checkpoint_scalar_bytes']
        assert proof['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    return {**report,'canonical_checkpoint_scale_rank_proofs':6}


def readout(directory):
    audit=FunctionType(losses.readout.__code__,{**vars(losses),'validate_results':validate_results},'readout')
    report=audit(directory);report['schema']='large_sft_checkpoint_scalar_pipeline_pilot_readout_v1'
    return report


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();args.output.write_text(json.dumps(readout(args.job_directory.resolve()),indent=2)+'\n')
    else:main()
