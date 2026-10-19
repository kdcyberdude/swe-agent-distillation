"""Original overlap training with native-warmed runtime-capacity packing.

The additional admission requires seven shape kernels per device compiled
during native warm-up and unchanged through measured bounded-codec visits.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_bounded_overlap_pipeline as parent
    from . import large_sft_dynamic_capacity_stage as candidate
except ImportError:
    import large_sft_bounded_overlap_pipeline as parent
    import large_sft_dynamic_capacity_stage as candidate

base=parent.base
_initialize=parent.Overlap.__init__
_mixed=SimpleNamespace(**{**vars(_initialize.__globals__['mixed']),'Stage':candidate.Stage})


class Overlap(parent.Overlap):
    __init__=FunctionType(_initialize.__code__,{**_initialize.__globals__,'mixed':_mixed},'__init__')


_training=SimpleNamespace(**{**vars(parent.make_execution.__globals__['training']),'Overlap':Overlap})
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'training':_training},'make_execution')


def dynamic_admission(plan):
    ref=plan['bounded_decoder_admission'];assert base.sha(ref['path'])==ref['sha256']
    proof=base.read(ref['path'])
    assert proof['admitted'] and proof['both_architectures7_shapes_warm_and_measured_stable']


def validate_plan(plan):
    checked=parent.validate_plan(plan);dynamic_admission(plan);return checked


_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')
_cleanup=FunctionType(parent._cleanup.__code__,{**parent._cleanup.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__file__':__file__,'validate_plan':validate_plan,
    'rank_main':rank_main,'cleanup_ranks':_cleanup},'main')


def check_compilation(results):
    assert len(results)==6 and all(len(result['rows'])==3 for result in results)
    for result in results:
        for repetition,row in enumerate(result['rows']):
            for document in row['documents']:
                for layer in document['execution']['layers']:
                    if layer['index'] not in parent.parent.GPU_MLP:continue
                    count=layer['value_cache']['dynamic_capacity_pack_variants']
                    assert type(count) is int and 1<=count<=7
                    assert layer['value_cache']['dynamic_capacity_loaded_pack_variants']==count
                    if repetition or document['document']==5:assert count==7,'Un-warmed pack geometry or measured specialization'
    return dict(all6_devices_exactly7_shapes_warm_and_stable_measured=True,measured_pack_compilation=False)


def validate_results(plan,results):
    report=parent.validate_results(plan,results);dynamic_admission(plan)
    return {**report,'dynamic_capacity_model_compilation':check_compilation(results)}


_readout=FunctionType(parent.readout.__code__,{**parent.readout.__globals__,'_readout':
    FunctionType(parent._readout.__code__,{**parent._readout.__globals__,'validate_results':validate_results},'readout')},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_dynamic_capacity_overlap_pilot_readout_v1','scope':__doc__,
        'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
