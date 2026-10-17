"""Default-off pack-reuse successor with canonical loader and pilot gates."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_checkpoint_scalar_pipeline as canonical
    from . import large_sft_global_native_pack_pipeline as native_pack
except ImportError:
    import large_sft_checkpoint_scalar_pipeline as canonical
    import large_sft_global_native_pack_pipeline as native_pack


def validate_plan(plan):
    checked=canonical.validate_plan(plan)
    native_pack.validate_plan(plan)
    base=canonical.original.base
    decoder=base.read(plan['native_pack_decoder_admission']['path'])
    baseline=base.read(plan['baseline_pipeline_pilot_acceptance']['path'])
    assert decoder['all2_canonical_native_pack_decoder_jobs_closed']
    assert decoder['checkpoint_layer_scalar_sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    assert baseline['canonical_checkpoint_scale_rank_proofs']==6
    return checked


rank_main=FunctionType(canonical.rank_main.__code__,{**canonical.rank_main.__globals__,
    'layers':native_pack._layers},'rank_main')
_main=FunctionType(canonical._main.__code__,{**canonical._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=canonical.launch.normalized_main(_main,__file__)


def validate_results(plan,results):
    report=canonical.validate_results(plan,results)
    dispatch=native_pack.validate_results(plan,results)
    return {**report,'native_global_forward_dispatch_scopes_checked':dispatch['native_global_forward_dispatch_scopes_checked']}


def readout(directory):
    audit=FunctionType(canonical.losses.readout.__code__,{**vars(canonical.losses),
        'validate_results':validate_results},'readout')
    report=audit(directory);report['schema']='large_sft_checkpoint_native_pack_pipeline_pilot_readout_v1'
    return report


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();args.output.write_text(json.dumps(readout(args.job_directory.resolve()),indent=2)+'\n')
    else:main()
