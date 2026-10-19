"""Full-model screen for deferred lossless MLP-record overflow checks.

Only select the admitted bounded mixed stage. Preserve original wire order,
decoder math, document sums, world AVG, clipping, AdamW and warm reset.
"""
import argparse
import inspect
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_overlap_pipeline as parent
    from . import large_sft_bounded_mixed_stage as candidate
except ImportError:
    import large_sft_overlap_pipeline as parent
    import large_sft_bounded_mixed_stage as candidate

base=parent.base
_mixed=SimpleNamespace(**{**vars(parent.training.mixed),'Stage':candidate.Stage})
_initialize=parent.training.Overlap.__init__


class Overlap(parent.training.Overlap):
    __init__=FunctionType(_initialize.__code__,{**_initialize.__globals__,'mixed':_mixed},'__init__')


_training=SimpleNamespace(**{**vars(parent.training),'Overlap':Overlap})
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'training':_training},'make_execution')
BEFORE="'six_document_KV_admission','receive_ahead_overlap'}"
AFTER="'six_document_KV_admission','receive_ahead_overlap','bounded_decoder_admission'}"


def validator_source():
    original=inspect.getsource(parent.validate_plan)
    assert original.count(BEFORE)==1;changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original
    return changed


_validation=dict(vars(parent))
exec(compile(validator_source(),__file__+':additional_bounded_decoder_admission','exec'),_validation)
_parent_validate=_validation['validate_plan']


def validate_plan(plan):
    checked=_parent_validate(plan)
    reference=plan['bounded_decoder_admission'];assert base.sha(reference['path'])==reference['sha256']
    proof=base.read(reference['path'])
    assert proof['admitted'] and proof['both_architectures_original_packets_LoRA_and_bounded_lifetimes_passed']
    assert proof['all12_native_warm_scopes_and12_bounded_groups_closed'] and proof['original_FP64_semantic_outlier_policy_unchanged']
    for name,digest in proof['source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')
_cleanup=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__file__':__file__,'validate_plan':validate_plan,
    'rank_main':rank_main,'cleanup_ranks':_cleanup},'main')
_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'validate_plan':validate_plan},'validate_results')


def check_bounded_results(results):
    assert len(results)==6 and all(len(result['rows'])==3 for result in results)
    controls={};counts=[0,0,0];capacity_bytes=0
    for rank,result in enumerate(results):
        for repetition,row in enumerate(result['rows']):
            for document in row['documents']:
                doc=document['document'];total=parent.training.mixed.memory.TOTALS[doc]
                for layer in document['execution']['layers']:
                    cache=layer['value_cache'];index=layer['index']
                    if index not in parent.GPU_MLP:
                        assert 'bounded_lossless_codec' not in cache
                        continue
                    proof=cache['bounded_lossless_codec']
                    assert proof==dict(native_warm_learning=repetition==0,record_encodes=32,record_decodes=32,
                        overflow_checks=0 if repetition==0 else 1,passed_before_first_decode=repetition>0,all_groups_and_flags_released=True)
                    capacities=cache['warm_record_capacities'];key=rank,index,doc
                    assert set(capacities)=={str(s) for s in range(0,total,1024)}
                    if repetition==0:
                        controls[key]=capacities
                        for start,value in capacities.items():
                            n=min(1024,total-int(start))*48384
                            assert value['values']==n and value['shape']==[n]
                            assert value['capacity']==candidate.cache.bounded.warm_capacity(value['native_escaped_blocks'],n//128)
                            capacity_bytes+=(value['capacity']-value['native_escaped_blocks'])*64
                    else:assert capacities==controls[key]
                    counts[repetition]+=1
    assert counts==[162,162,162] and len(controls)==162
    return dict(native_warm_cache_scopes=162,bounded_measured_groups_checked_and_closed=324,
        bounded_measured_records_exactly_retired=324*32,capacities_unchanged_after_native_warm=True,
        sum_capacity_slack_bytes_across_all_warm_records=capacity_bytes)


def validate_results(plan,results):
    report=_validate(plan,results)
    return {**report,'bounded_lossless_model_proof':check_bounded_results(results)}


_readout=FunctionType(parent.readout.__code__,{**parent.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_bounded_lossless_overlap_pilot_readout_v1','scope':__doc__,
        'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
