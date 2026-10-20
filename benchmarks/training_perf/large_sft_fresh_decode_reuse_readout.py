"""Original model closure plus exact retained weights, row release and endpoint."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_decode_reuse_model as model
    from . import large_sft_fresh_async_completion_readout as parent
    from . import large_sft_fresh_global47_readout as comparison
except ImportError:
    import large_sft_fresh_decode_reuse_model as model
    import large_sft_fresh_async_completion_readout as parent
    import large_sft_fresh_global47_readout as comparison
base=model.base
closed_parent=SimpleNamespace(**{**vars(model.parent),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'parent':closed_parent},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_completion=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'read_async':read_async},'closed')


def closed(directory):
    directory=Path(directory);report=read_completion(directory);job=base.read(directory/'job.json')
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    assert ['frozen_input_embedding_rows' in result for result in results]==[False,False,True,False,False,False]
    row=results[2]['frozen_input_embedding_rows'];operation=model.reference(plan['embedding_rows_operation'])['frozen_rows']
    for key in ('original_vocab','hidden','selected_rows','row_ID_sha256','original_weight_bytes','retained_weight_and_map_bytes','freed_logical_bytes',
        'selected_scaled_embedding_words_exact','measured_requested_byte_decrease_after_CUDA_join','original_parameter_object_released'):assert row[key]==operation[key]
    assert row['full_head_retained_on_last_stage_required'] and not row['training_objective_or_arithmetic_changed']
    assert results[5]['full_tied_LM_head_shape']==[262144,5376]
    for rank,result in enumerate(results):
        look=result['GPU2_host_field_lookahead'];assert look['rank']==rank and look['enabled']==(rank==2) and look['restored'] and not look['failed']
        if rank==2:
            assert sum(context['calls'] for context in look['contexts'])==9*32*6*3
            assert sum(context['prefetched_logical_bytes'] for context in look['contexts'])>0
        else:assert not look['contexts']
        cache=result['prepared_weights_after_close']
        if rank==2:
            retained=cache['decoded_weight_residency'];assert retained['selected_stems']==sorted(model.SELECTED)
            assert retained['cap_bytes']==retained['peak_bytes']==retained['released_after_join_bytes']==model.RESIDENT_BYTES
            assert retained['live_bytes']==0 and retained['misses']==10 and retained['hits']>1000
        else:assert 'decoded_weight_residency' not in cache
    control_plan=model.reference(plan['reuse_control_plan']);byte_control=control_plan['completion_control_plan']
    control=Path(model.reference(byte_control)['queue_directory'])/'worker';compare=comparison.payloads_exact;gradients=[]
    for rank,result in enumerate(results):
        previous=base.read(control/f'rank{rank}.result.json');assert result['initial_adapter_sha256']==previous['initial_adapter_sha256']
        for new,old in zip(result['owned_document_gradients'],previous['owned_document_gradients'],strict=True):
            assert new['repetition']==old['repetition'] and compare(new['path'],old['path'])==1
            gradients.append(dict(rank=rank,repetition=new['repetition'],all_tensor_words_equal=True))
    assert len(gradients)==18 and compare(directory/'worker/rank0.training-state.safetensors',control/'rank0.training-state.safetensors')==880
    return {**report,'schema':'large_sft_fresh_decode_reuse_readout_v1','all18_owned_gradient_words_exact':True,'all880_endpoint_words_exact':True,
        'owned_gradient_checks':gradients,'frozen_input_embedding_rows':row,'GPU5_full_tied_head_verified':True,'total_cache_sites':31,
        'decoded_weight_residency':results[2]['prepared_weights_after_close']['decoded_weight_residency'],
        'GPU2_host_field_lookahead':results[2]['GPU2_host_field_lookahead'],'byte_control_plan':byte_control,
        'short_endpoint_quality_reusable_by_exact_words':True,'MFU_qualified':False,'sustained600_qualified':False,'training_quality_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
