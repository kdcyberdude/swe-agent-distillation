"""Bounded native host-relay pilot with three additional lossless MLP caches.

Layers33/47/52 use the existing integer codec on GPUs1/4/5 respectively.
The original schedule, arithmetic, objective and hard memory caps remain.
"""
import argparse
import inspect
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_global47_cache as placement
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_global47_cache as placement

base=parent.base;native=parent.parent
ADDED=(33,47,52)
GPU_MLP=tuple(sorted((*native.GPU_MLP,*ADDED)))
assert len(GPU_MLP)==34 and not set(ADDED)&set(native.GPU_MLP)
schedule=SimpleNamespace(**{**vars(native.schedule),'GPU_MLP':GPU_MLP})
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'GPU_MLP':GPU_MLP},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,'schedule':schedule},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker,'anchors':placement},'rank_main')


def validate_plan(plan):
    previous=native.reference(plan['extra_cache_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','token_GPU_MLP','extra_cache_control_plan',
        'extra_cache_control_readout','extra_cache_memory_review','extra_cache_global47_admission'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in changed),'Preserve recipe, schedule, arithmetic, caps and updates'
    assert previous['token_GPU_MLP']==list(native.GPU_MLP) and plan['token_GPU_MLP']==list(GPU_MLP)
    control=native.reference(plan['extra_cache_control_readout'])
    assert control['passed'] and control['all_host_relay_lifecycle_and_buffer_bounds_exact']
    proof=native.reference(plan['extra_cache_global47_admission'])
    assert proof['physical_gpu']==4 and proof['GPU_MLP']==list(placement.AFTER)
    assert proof['actual_forward_root_hashes_exact']==2688 and proof['per_document_BF16_gradient_tensors_exact']==288
    assert proof['all_source_bindings_restored'] and proof['all_owners_closed']
    assert proof['native_decode_operation']==plan['marlin_native_decode_operation']
    memory=native.reference(plan['extra_cache_memory_review'])
    assert memory['added_cache_layers']==list(ADDED) and memory['admit_one_bounded_model_fit_and_cost_screen']
    assert memory['arithmetic_and_codec_unchanged'] and not memory['actual_model_memory_qualified']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    assert Path(plan['artifact_directory']).name==Path(plan['queue_directory']).name==plan['job_label']
    return {**plan,'_checkpoint_identity_verified':native.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


def validator_source():
    return placement.replace(inspect.getsource(native.validate_results),[
        ('(cached,local,global_scopes)==(558,900,180)','(cached,local,global_scopes)==(612,900,180)')])


scope={**native.validate_results.__globals__,'GPU_MLP':GPU_MLP,'schedule':schedule,'validate_plan':validate_plan}
exec(compile(validator_source(),__file__+':same_caps_lifetimes_and_math_extra_cache_count','exec'),scope)
_native_validate=scope['validate_results']
_host_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'_validate':_native_validate},'validate_results')


def validate_results(plan,results):
    report=_host_validate(plan,results);checked=0
    for rank,result in enumerate(results):
        assert result['root_anchor_binding']['global47_source_binding_restored']
        for row in result['rows']:
            for document in row['documents']:
                for layer in document['execution']['layers']:
                    if layer['index'] not in ADDED:continue
                    assert rank=={33:1,47:4,52:5}[layer['index']]
                    cache=layer['value_cache']
                    assert cache['lossless_GPU_MLP'] and not cache['floating_point_cache_arithmetic_changed']
                    assert cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==32
                    assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
                    checked+=1
    assert checked==54
    return {**report,'additional_lossless_cache_scopes_checked':checked,'added_cache_layers':list(ADDED)}


_readout=FunctionType(native.readout.__code__,{**native.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_additional_MLP_cache_model_pilot_v1','scope':__doc__,
        'MFU_qualified':False,'training_quality_qualified':False,'sustained600s_qualified':False}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
