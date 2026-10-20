"""Original deep model closure,32 cache placements and exact row/head evidence."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_rows_cache32_model as model
    from . import large_sft_fresh_async_completion_readout as parent
    from . import large_sft_fresh_global47_readout as comparison
except ImportError:
    import large_sft_fresh_rows_cache32_model as model
    import large_sft_fresh_async_completion_readout as parent
    import large_sft_fresh_global47_readout as comparison

base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate,'GPU_MLP':model.GPU_MLP})
old_legacy=parent.validate_results.__globals__['legacy']
legacy=SimpleNamespace(**{**vars(old_legacy),'GPU_MLP':model.GPU_MLP,'schedule':model.schedule})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model,'legacy':legacy},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_completion=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'read_async':read_async},'closed')


def closed(directory):
    directory=Path(directory);report=read_completion(directory)
    job=base.read(directory/'job.json');path=job['command'][job['command'].index('--plan')+1]
    plan=base.read(directory/'sources'/job['source_sha256'][path]);results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    assert ['frozen_input_embedding_rows' in result for result in results]==[False,False,True,False,False,False]
    row=results[2]['frozen_input_embedding_rows'];operation=model.reference(plan['embedding_rows_operation'])['frozen_rows']
    for key in ('original_vocab','hidden','selected_rows','row_ID_sha256','original_weight_bytes','retained_weight_and_map_bytes','freed_logical_bytes',
        'selected_scaled_embedding_words_exact','measured_requested_byte_decrease_after_CUDA_join','original_parameter_object_released'):
        assert row[key]==operation[key],key
    assert row['full_head_retained_on_last_stage_required'] and not row['training_objective_or_arithmetic_changed']
    assert results[5]['full_tied_LM_head_shape']==[262144,5376]
    assert not any('GPU2_kernel_profile' in result for result in results)
    for result in results:
        for epoch in result['rows']:
            for document in epoch['documents']:
                layers=document['execution']['layers']
                assert {layer['index'] for layer in layers if layer['value_cache']['lossless_GPU_MLP']}==set(model.GPU_MLP)&{layer['index'] for layer in layers}
    control_plan=model.reference(plan['row_cache_control_plan'])
    byte_control_plan=model.reference(control_plan['completion_control_plan']);control=Path(byte_control_plan['queue_directory'])/'worker'
    # Reuse the retained scalar-safe tensor comparator; the old endpoint's
    # native quality evidence is reusable only if all actual words match.
    compare=comparison.payloads_exact
    gradients=[]
    for rank,result in enumerate(results):
        previous=base.read(control/f'rank{rank}.result.json');assert result['initial_adapter_sha256']==previous['initial_adapter_sha256']
        for new,old in zip(result['owned_document_gradients'],previous['owned_document_gradients'],strict=True):
            assert new['repetition']==old['repetition'] and compare(new['path'],old['path'])==1
            gradients.append(dict(rank=rank,repetition=new['repetition'],all_tensor_words_equal=True))
    assert len(gradients)==18 and compare(directory/'worker/rank0.training-state.safetensors',control/'rank0.training-state.safetensors')==880
    memory=model.reference(plan['row_cache_memory_review']);performance=model.reference(plan['row_cache_control_readout'])
    return {**report,'schema':'large_sft_fresh_rows_cache32_model_readout_v1','all18_control_owned_gradient_words_exact':True,
        'all880_control_endpoint_words_exact':True,'owned_gradient_checks':gradients,'frozen_input_embedding_rows':row,
        'GPU5_full_tied_head_verified':True,'GPU2_extra_local_cache_layer':3,'total_cache_sites':32,
        'byte_control_plan':control_plan['completion_control_plan'],'short_endpoint_quality_reusable_by_exact_words':True,
        'above_completion_control_short_MFU':report['measured_loop_MFU_percent']>performance['measured_loop_MFU_percent'],
        'prior_short_to_partial_long_empirical_margin_MFU':memory['conservative_short_MFU_before_new600'],
        'meets_empirical_sustained_admission_margin':report['measured_loop_MFU_percent']>=memory['conservative_short_MFU_before_new600'],
        'MFU_qualified':False,'sustained600_qualified':False,'training_quality_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
