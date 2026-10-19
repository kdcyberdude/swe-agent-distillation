"""Two-update host-relay screen with one fixed lossless cache46-to47 swap."""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_global47_cache as placement
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_global47_cache as placement

base=parent.base
native=parent.parent
GPU_MLP=placement.swap(native.GPU_MLP)
schedule=SimpleNamespace(**{**vars(native.schedule),'GPU_MLP':GPU_MLP})
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'GPU_MLP':GPU_MLP},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,'schedule':schedule},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker,'anchors':placement},'rank_main')


def validate_plan(plan):
    previous=native.reference(plan['global47_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','token_GPU_MLP','global47_control_plan',
        'global47_control_readout','global47_stage_admission'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in changed),'Cache placement must preserve recipe and caps'
    assert previous['token_GPU_MLP']==list(native.GPU_MLP) and plan['token_GPU_MLP']==list(GPU_MLP)
    control=native.reference(plan['global47_control_readout'])
    assert control['passed'] and control['all_host_relay_lifecycle_and_buffer_bounds_exact']
    job=native.reference(control['records']['job'])
    assert job['command'][job['command'].index('--plan')+1]==plan['global47_control_plan']['path']
    proof=native.reference(plan['global47_stage_admission'])
    assert proof['physical_gpu']==4 and proof['GPU_MLP']==list(placement.AFTER)
    assert proof['actual_forward_root_hashes_exact']==2688 and proof['per_document_BF16_gradient_tensors_exact']==288
    assert proof['original_combined_GPU_cap_bytes']==22*2**30
    assert proof['peak_Torch_reserved_plus_external_bytes']<=proof['original_combined_GPU_cap_bytes']
    assert proof['all_source_bindings_restored'] and proof['all_owners_closed']
    assert proof['native_decode_operation']==plan['marlin_native_decode_operation']
    assert proof['host_pool_bytes_unchanged'] and proof['fixed_codec_growth_bound_within_current_GPU4_headroom']
    assert proof['admit_one_bounded_model_pilot'] and not proof['MFU_qualified']
    for path,digest in proof['runtime_source_sha256'].items():assert plan['source_sha256'][path]==digest
    assert Path(plan['queue_directory']).name==Path(plan['artifact_directory']).name==plan['job_label']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':native.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


_native_validate=FunctionType(native.validate_results.__code__,{**native.validate_results.__globals__,
    'validate_plan':validate_plan,'GPU_MLP':GPU_MLP,'schedule':schedule},'validate_results')
_host_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'_validate':_native_validate},'validate_results')


def validate_results(plan,results):
    report=_host_validate(plan,results)
    assert all(r['root_anchor_binding']['global47_source_binding_restored'] for r in results)
    checks=0
    for row in results[4]['rows']:
        for document in row['documents']:
            layers={layer['index']:layer for layer in document['execution']['layers']}
            assert not layers[46]['value_cache']['lossless_GPU_MLP']
            cache=layers[47]['value_cache']
            assert cache['lossless_GPU_MLP'] and cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==32
            assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
            checks+=1
    assert checks==18
    return {**report,'global47_cache_scopes_checked':checks,'fixed_46to47_cache_placement_verified':True}


_readout=FunctionType(native.readout.__code__,{**native.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_global47_cache_model_pilot_v1','scope':__doc__,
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
